"""Ring-marking pages with the air-photo review page's drag-to-size marking, written under results/: `stacks` (default),
the 18 1936-38 stack tiles beside lidar canopy and bare ground; `hunt`, every 2.6 km cell holding a listed ring;
`sweep`, lidar_cluster_sweep.py's shortlisted sites. Lidar chips are fetched once by lidar_wms_chips.py into each page's
img/."""

import base64
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from httpx import Client
from PIL import Image

from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon, rings
from boreal_rings.sweeps.lidar_cluster_sweep import ON_RAMP, ON_STOPS, proxy
from boreal_rings.views import ontario_block_views as ontario_views

R = "results"
PX = 1000  # chip side, the stack chips' full resolution
HALF_KM = 1.3  # tile half-side, the air-photo stack tiles'
SMALL = "data/airphoto/marks-small-2026-11-29.csv"
HUNT = "data/airphoto/marks-hunt-2026-11-29.csv"
SWEEP = "data/airphoto/marks-sweep-2026-11-29.csv"
CLUSTER_SITES, CLUSTER_M = ("s000", "s001", "s004", "s005", "s023"), 10_000  # probe.md's follow-ups of 2026-11-30
N_CONTROLS, CONTROL_SEED, CONTROL_FAR_M = 50, 20261130, 30_000  # its amendment: blind control tiles
VIEWS = ("mhc", "bw")  # canopy height and the detector's grey canopy view
BLANK = 20_000  # bytes; a chip outside the Quebec lidar is one flat colour, about 4 kB


def small(path: str) -> str:
    """Return an image shrunk to the page size as a JPEG data URL."""
    with tempfile.NamedTemporaryFile(suffix=".jpg") as t:
        cmd = ["sips", "-Z", str(PX), "-s", "format", "jpeg", "-s", "formatOptions", "80", path, "--out", t.name]
        subprocess.run(cmd, check=True, capture_output=True)
        return "data:image/jpeg;base64," + base64.b64encode(open(t.name, "rb").read()).decode()


def stacks() -> list[dict]:
    """Return the air-photo stack tiles with their lidar views."""
    page = open(f"{R}/airphoto-review/review.html").read()
    found = re.search(r"const F=(\[.*?\]),K=", page, re.S)
    if found is None:
        raise SystemExit("no frame list on the air-photo review page")
    return [
        {
            "key": f["key"],
            "title": f["title"].split(":")[0],
            "rings": f["rings"],
            "lat": f["lat"],
            "lon": f["lon"],
            "half": f["half"],
            "img": [
                small(f"{R}/airphoto-review/img/{f['key']}o.jpg"),
                small(f"{R}/then-now/mhc/{f['key']}.png"),
                small(f"{R}/then-now/ombre/{f['key']}.png"),
            ],
        }
        for f in json.loads(found[1])
        if f.get("stack")
    ]


def _known() -> list[tuple[float, float, float]]:
    known = [(r["lat"], r["lon"], r["d"]) for r in rings()]
    for path in (SMALL, HUNT):
        known += [(float(m["lat"]), float(m["lon"]), float(m["diameter_m"])) for m in csv.DictReader(open(path))]
    return known


def hunt(out: str) -> list[dict]:
    """Return one tile per lattice cell holding a listed ring."""
    known = _known()
    side, lat0 = 2 * HALF_KM * 1000, 49.8  # one lattice for the whole belt
    cells = sorted(
        {(math.floor(a * M_LAT / side), math.floor(b * m_lon(lat0) / side)) for a, b, _ in known}, reverse=True
    )
    centres = [
        (f"h{n:03d}", (cy + 0.5) * side / M_LAT, (cx + 0.5) * side / m_lon(lat0)) for n, (cy, cx) in enumerate(cells)
    ]
    return _tiles(out, centres, known)


def clusters(out: str) -> tuple[list[dict], dict[str, str]]:
    """Return shuffled cluster and control tiles and the key each blind name hides."""
    sites = json.load(open(f"{R}/sweep-lidar/shortlist.json"))
    marks = [(float(m["lat"]), float(m["lon"])) for m in csv.DictReader(open(SWEEP)) if m["lat"]]
    side, lat0, seen, centres = 2 * HALF_KM * 1000, 49.8, set(), []  # the hunt page's lattice
    for key in CLUSTER_SITES:
        s = sites[int(key[1:])]
        cy0, cx0 = math.floor(s["lat"] * M_LAT / side), math.floor(s["lon"] * m_lon(lat0) / side)
        near = []
        for cy in range(cy0 - 5, cy0 + 6):
            for cx in range(cx0 - 8, cx0 + 9):
                lat, lon = (cy + 0.5) * side / M_LAT, (cx + 0.5) * side / m_lon(lat0)
                d = math.hypot((lat - s["lat"]) * M_LAT, (lon - s["lon"]) * m_lon(s["lat"]))
                if d <= CLUSTER_M and (cy, cx) not in seen:
                    near.append((d, cy, cx, lat, lon))
        for _d, cy, cx, lat, lon in sorted(near):
            seen.add((cy, cx))
            centres.append((f"{key}-{len(centres):03d}", lat, lon))
    lats = [sites[int(k[1:])]["lat"] for k in CLUSTER_SITES]
    avoid = [(a, b) for a, b, _ in _known()] + marks + [(s["lat"], s["lon"]) for s in sites]
    scored = {json.loads(line)["key"]: json.loads(line)["dets"] for line in open(f"{R}/sweep-lidar/scores.jsonl")}
    pool = [
        c
        for c in json.load(open(f"{R}/sweep-lidar/cells.json"))
        if c.get("src", "qc") == "qc"
        and scored.get(c["key"]) == []
        and min(lats) - 1 <= c["lat"] <= max(lats) + 1
        and all(math.hypot((c["lat"] - a) * M_LAT, (c["lon"] - b) * m_lon(c["lat"])) > CONTROL_FAR_M for a, b in avoid)
    ]
    rng = np.random.default_rng(seed=CONTROL_SEED)
    picks = rng.choice(len(pool), size=N_CONTROLS, replace=False)
    centres += [(f"c{n:03d}", pool[i]["lat"], pool[i]["lon"]) for n, i in enumerate(picks)]
    rows = _tiles(out, centres, [])
    rng.shuffle(rows)
    names = {}
    for n, r in enumerate(rows):
        names[f"t{n:03d}"] = r["key"]
        r["key"], r["title"] = f"t{n:03d}", ""
    return rows, names


def sweep(out: str) -> list[dict]:
    """Return a tile per shortlisted Quebec sweep site."""
    sites = json.load(open(f"{R}/sweep-lidar/shortlist.json"))
    return _tiles(out, [(f"s{n:03d}", c["lat"], c["lon"]) for n, c in enumerate(sites)], _known())


def sweep_on(out: str) -> list[dict]:
    """Return a tile per shortlisted Ontario sweep site, rendering its lidar views."""
    sites = [c for c in json.load(open(f"{R}/sweep-lidar/shortlist-all.json")) if c.get("src", "qc") == "on"]
    client = Client(timeout=300, headers={"User-Agent": "centaur-renaissance-research/0.1 (research probe)"})
    rows = []
    for n, c in enumerate(sites):
        key = f"o{n:03d}"
        paths = [f"{out}/img/{ly}/{key}.png" for ly in VIEWS]
        if not os.path.exists(paths[1]):
            h = ontario_views._export(client=client, v=c)
            if h is None:
                continue  # an empty reply: the server failed on this view
            ok = h > ontario_views.NODATA / 2
            rgb = np.stack([np.interp(np.clip(h, 0, 25), ON_STOPS, ON_RAMP[:, k]) for k in range(3)], -1)
            a = np.dstack([rgb, np.where(ok, 255.0, 0.0)])
            for path in paths:
                os.makedirs(os.path.dirname(path), exist_ok=True)
            Image.fromarray(a.astype(np.uint8), "RGBA").save(paths[0])
            (proxy(a) or Image.new("L", (PX, PX))).save(paths[1])
        title, img = f"{c['lat']:.4f} N, {-c['lon']:.4f} W", [p[len(out) + 1 :] for p in paths]
        rows.append({"key": key, "title": title, "rings": [], "lat": c["lat"], "lon": c["lon"],
                     "half": ontario_views.HALF_KM * 1000, "img": img})  # fmt: skip
    return rows


def _tiles(out: str, centres: list[tuple[str, float, float]], known: list[tuple[float, float, float]]) -> list[dict]:
    rows, todo = [], []
    for key, lat, lon in centres:
        half_lat, half_lon = HALF_KM * 1000 / M_LAT, HALF_KM * 1000 / m_lon(lat)
        inside = [
            [
                round(0.5 + (b - lon) / (2 * half_lon), 4),
                round(0.5 - (a - lat) / (2 * half_lat), 4),
                round(d / 4 / HALF_KM / 1000, 4),
            ]
            for a, b, d in known
            if abs(a - lat) < 1.2 * half_lat and abs(b - lon) < 1.2 * half_lon
        ]
        rows.append({"key": key, "title": f"{lat:.4f} N, {-lon:.4f} W", "rings": inside, "lat": lat, "lon": lon,
                     "half": HALF_KM * 1000, "img": [f"img/{ly}/{key}.png" for ly in VIEWS]})  # fmt: skip
        if not os.path.exists(f"{out}/img/mhc/{key}.png"):
            todo.append(f"{key},{lat},{lon}")
    for ly in VIEWS:
        os.makedirs(f"{out}/img/{ly}", exist_ok=True)
    if todo:
        cmd = [
            sys.executable,
            "-m",
            "boreal_rings.sources.lidar_wms_chips",
            f"{out}/img/mhc",
            str(HALF_KM),
            str(PX),
            *todo,
        ]
        subprocess.run(cmd, check=True)
    rows = [r for r in rows if os.path.getsize(f"{out}/{r['img'][0]}") > BLANK]  # Ontario: no Quebec lidar
    for r in rows:
        bw = f"{out}/{r['img'][1]}"
        if not os.path.exists(bw):
            g = proxy(np.asarray(Image.open(f"{out}/{r['img'][0]}").convert("RGBA")).astype(float))
            (g or Image.new("L", (PX, PX))).save(bw)
    return rows


VERDICTS = (
    '<button data-v="no ring visible">No ring visible</button><button data-v="man-made">Man-made</button>'
    '<button data-v="unsure">Unsure</button><button data-v="looks right">Looks right ✓</button> '
)
DENSITY = (
    "".join(
        f'<button data-v="{v}">{v[0].upper() + v[1:]}</button>'
        for v in ("many rings", "a few rings", "no ring visible", "man-made", "unsure")
    )
    + " "
)

HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Ring Views</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2dfd8;--acc:#2f6f5e}
@media (prefers-color-scheme:dark){:root{--bg:#191917;--fg:#ecebe6;--mut:#a3a29c;--line:#34332f;--acc:#7cc4ad}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px}
#bar{position:sticky;top:0;background:var(--bg);padding:8px 0;z-index:2;border-bottom:1px solid var(--line)}
.lg{color:var(--mut);text-align:justify;hyphens:auto;max-width:900px}
.t{padding:10px 0;border-bottom:1px solid var(--line)} .m{color:var(--mut)}
.row{display:flex;gap:6px;flex-wrap:nowrap;user-select:none;-webkit-user-select:none}
.box{width:var(--s);height:var(--s);position:relative;background:#000;cursor:crosshair;overflow:hidden}
.box.ombre img{filter:brightness(.62) contrast(3)}
.box img{width:100%;height:100%;display:block}
.k,.y{position:absolute;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none;border:1.5px solid #22c55e}
.y{border:2px solid #f97316;pointer-events:auto;cursor:pointer}
.ch{color:#f97316;font-weight:600} .hidedone .t.done{display:none}
.hide .k{display:none} .hideyou .y{display:none}
button{margin:0 6px 0 0;padding:5px 10px;border:1px solid var(--line);background:none;color:var(--fg);border-radius:6px}
button.on{background:var(--acc);color:var(--bg)}
</style></head><body><div id="bar"><b>Ring views, __N__ tiles</b> · <span id="sum"></span> ·
size <button data-s="220">S</button><button data-s="360">M</button><button data-s="520">L</button>
<button data-s="760">XL</button><button
data-s="1000">XXL</button><button data-s="fit">Fit</button> · <button id="tg">Hide known (H)</button> <button id="ty">Hide yours (Y)</button>
<button id="hd">Hide done</button> <button id="csv">Download CSV</button></div>
<p class="lg">__INTRO__ Listed rings are hidden; H shows them in green. Click any image where you see an
unlisted ring to place its centre; the circle then follows the mouse, so move to the ring's edge at your own pace and
click again to fix it (a second click on the centre gives the default size, Esc cancels). Pressing and dragging to the
edge still works. Click an orange circle to remove it. Each mark shows on every image of the row, so you can
check it in the others. <b>No ring visible</b>,
<b>Unsure</b> and <b>Looks right</b> record the tile as looked at; a tile left without a verdict counts as no ring and not man-made, and the CSV says so. Marks are saved in this browser; press <b>Download
CSV</b> at the end. ↓ or → goes to the next tile, ↑ or ← to the previous one.</p><div id="list"></div><script>
const T=__ROWS__,K='__KEY__',SK='small-rings-size-v2',LY=__LAYERS__;
const get=k=>{try{return localStorage.getItem(k)}catch(e){return null}},
 put=(k,v)=>{try{localStorage.setItem(k,v)}catch(e){}};
let M=JSON.parse(get(K)||'{}'),busy=0;
const old=K==='small-rings-v2'?JSON.parse(get('small-rings-v1')||'{}'):{};
Object.entries(old).forEach(([k,a])=>{if(!M[k])M[k]={verdict:'ring',rings:a.map(p=>[p[0],p[1],0.012,p[2]])}});
const OM=__OLD__;if(OM.k)Object.entries(JSON.parse(get(OM.k)||'{}')).forEach(([k,a])=>{const n=OM.m[k];if(n&&!M[n])M[n]=a});
const cur=k=>M[k]||{verdict:'',rings:[]},save=()=>put(K,JSON.stringify(M));
function set(k,st){M[k]=st;save();draw(k);sum()}
function size(s){const r=document.querySelector('.row'),aw=r?r.clientWidth:innerWidth-60,
 w=s==='fit'?Math.floor((aw-6*(LY.length-1))/LY.length)-1:s;
 document.body.style.setProperty('--s',w+'px');put(SK,s);
 document.querySelectorAll('[data-s]').forEach(b=>b.classList.toggle('on',b.dataset.s==s))}
const list=document.getElementById('list'),at=(b,e)=>{const q=b.getBoundingClientRect();
 return[(e.clientX-q.left)/q.width,(e.clientY-q.top)/q.height]};
T.forEach(t=>{const d=document.createElement('div');d.className='t';d.id=t.key;
 d.innerHTML=`<div><b>${t.key}</b> <span class="m">${t.title?t.title+' · '+t.rings.length+' listed':''}</span> ·
  <span class="st"></span></div>
  <div class="row"></div><div style="margin-top:6px">__BUTTONS__<button data-x="1">Clear</button></div>`;
 t.img.forEach((src,i)=>{const b=document.createElement('div');b.className='box '+LY[i];
  b.innerHTML=`<img src="${src}" draggable="false" alt="${LY[i]}">`;
  t.rings.forEach(([x,y,r])=>{const c=document.createElement('div');c.className='k';
   Object.assign(c.style,{left:x*100+'%',top:y*100+'%',width:r*200+'%',height:r*200+'%'});b.appendChild(c)});
  b.querySelector('img').onmousedown=e=>{e.preventDefault();if(busy)return;busy=1;
   const p=at(b,e),g=document.createElement('div');g.className='y';
   g.style.left=p[0]*100+'%';g.style.top=p[1]*100+'%';b.appendChild(g);let r=0.012,armed=0;
   const sz=()=>{g.style.width=g.style.height=2*r*100+'%'};sz();
   const mv=m=>{const q=at(b,m),dd=Math.hypot(q[0]-p[0],q[1]-p[1]);r=dd<0.006?0.012:dd;sz()};
   const end=keep=>{['mousemove','mouseup','mousedown','keydown'].forEach((n,j)=>
     document.removeEventListener(n,[mv,up,dn,esc][j],true));g.remove();busy=0;if(!keep)return;const c=cur(t.key);
    set(t.key,{verdict:'ring',rings:[...c.rings,[+p[0].toFixed(4),+p[1].toFixed(4),+r.toFixed(4),i]]})};
   const up=()=>{if(!armed&&r*b.getBoundingClientRect().width>=14)end(1);else armed=1};
   const dn=m=>{if(!armed)return;m.preventDefault();m.stopPropagation();end(1)};
   const esc=k=>{if(k.key==='Escape')end(0)};
   document.addEventListener('mousemove',mv,true);document.addEventListener('mouseup',up,true);
   document.addEventListener('mousedown',dn,true);document.addEventListener('keydown',esc,true)};
  d.querySelector('.row').appendChild(b)});
 d.querySelectorAll('button[data-v]').forEach(b=>b.onclick=()=>set(t.key,{verdict:b.dataset.v,
  rings:b.dataset.v==='no ring visible'?[]:cur(t.key).rings}));
 d.querySelector('button[data-x]').onclick=()=>{delete M[t.key];save();draw(t.key);sum()};
 list.appendChild(d);draw(t.key)});
function draw(k){const d=document.getElementById(k),c=cur(k);d.querySelectorAll('.y').forEach(e=>e.remove());
 d.querySelectorAll('.box').forEach(b=>c.rings.forEach((r,j)=>{const g=document.createElement('div');g.className='y';
  Object.assign(g.style,{left:r[0]*100+'%',top:r[1]*100+'%',width:r[2]*200+'%',height:r[2]*200+'%'});g.title='remove';
  g.onmousedown=e=>e.stopPropagation();g.onclick=e=>{e.stopPropagation();const rs=c.rings.filter((_,i)=>i!==j);
   set(k,{verdict:rs.length?'ring':'',rings:rs})};b.appendChild(g)}));
 d.querySelector('.st').innerHTML=c.verdict?
  `<span class="ch">you: ${c.verdict}${c.rings.length?' ('+c.rings.length+')':''}</span>`
  :'not looked at';
 d.querySelectorAll('button[data-v]').forEach(b=>b.classList.toggle('on',b.dataset.v===c.verdict));
 d.classList.toggle('done',!!c.verdict)}
function sum(){let n=0,dn=0;T.forEach(t=>{const c=cur(t.key);n+=c.rings.length;if(c.verdict)dn++});
 document.getElementById('sum').textContent=`${n} rings marked, ${dn} of ${T.length} tiles looked at`}
const tog=(id,cls)=>{const f=()=>document.getElementById(id).classList.toggle('on',document.body.classList.toggle(cls));
 document.getElementById(id).onclick=f;return f};
const fk=tog('tg','hide'),fy=tog('ty','hideyou');tog('hd','hidedone');
function go(s){const vs=[...list.children].filter(x=>x.offsetParent!==null);if(!vs.length)return;let i=0;
 vs.forEach((x,j)=>{if(Math.abs(x.getBoundingClientRect().top-60)<Math.abs(vs[i].getBoundingClientRect().top-60))i=j});
 vs[Math.max(0,Math.min(vs.length-1,i+s))].scrollIntoView({block:'start'});scrollBy(0,-60)}
document.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k==='h')fk();if(k==='y')fy();
 const s={arrowdown:1,arrowright:1,arrowup:-1,arrowleft:-1}[k];if(s){e.preventDefault();go(s)}});
document.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>size(b.dataset.s));
document.getElementById('csv').onclick=()=>{const L=[['tile','verdict','lat','lon','diameter_m','x','y','r','layer']];
 T.forEach(t=>{const c=cur(t.key),v=c.verdict||'no ring visible';if(!c.rings.length)L.push([t.key,v,'','','','','','','']);
  c.rings.forEach(r=>L.push([t.key,c.verdict,(t.lat-(2*r[1]-1)*t.half/111200).toFixed(5),
   (t.lon+(2*r[0]-1)*t.half/(111200*Math.cos(t.lat*Math.PI/180))).toFixed(5),Math.round(4*r[2]*t.half),r[0],r[1],r[2],
   LY[r[3]]]))});
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([L.map(r=>r.join(',')).join('\n')+'\n'],{type:'text/csv'}));
 a.download='__MODE__-rings-'+new Date().toISOString().slice(0,10)+'.csv';a.click()};
size(get(SK)||'fit');fk();sum();
addEventListener('resize',()=>{if(get(SK)==='fit')size('fit')});
</script></body></html>"""

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "stacks"
    buttons, old = VERDICTS, {}
    if mode == "sweep":
        out, layers, key = f"{R}/ring-sweep", list(VIEWS), "ring-sweep-v1"
        rows = sweep(out)
        intro = (
            f"Each row is one 2.6 km site picked by the lidar sweep, {len(rows)} sites across Quebec's lidar, none"
            " within 2.5 km of a view you have seen: lidar canopy height and the detector's grey canopy view."
            " No detector circles are drawn, so mark only what you see."
        )
    elif mode == "clusters":
        out, layers, key = f"{R}/ring-clusters", list(VIEWS), "ring-clusters-v2"
        rows, names = clusters(out)
        json.dump(names, open(f"{out}/keys.json", "w"))
        back = {v: k for k, v in names.items()}
        old = {"k": "ring-clusters-v1", "m": back}
        buttons = DENSITY
        intro = (
            f"Each row is one 2.6 km tile, {len(rows)} in shuffled order: most lie within 10 km of a sweep site"
            " where you marked rings, and some are blind controls from belt forest far from any ring. Lidar"
            " canopy height and the detector's grey canopy view. Give each tile one call for how many rings it"
            " holds; marking single rings is optional. Your earlier marks are carried over."
        )
    elif mode == "sweep-on":
        out, layers, key = f"{R}/ring-sweep-on", list(VIEWS), "ring-sweep-on-v1"
        rows = sweep_on(out)
        intro = (
            f"Each row is one 2.5 km Ontario site picked by the lidar sweep, {len(rows)} sites: Ontario's lidar"
            " canopy height in Quebec's colours and the detector's grey canopy view. The detector learnt on Quebec"
            " only, so expect more misses here."
        )
    elif mode == "hunt":
        out, layers, key = f"{R}/ring-hunt", list(VIEWS), "ring-hunt-v1"
        rows = hunt(out)
        intro = (
            f"Each row is one 2.6 km cell holding at least one listed ring, {len(rows)} cells over the Quebec part"
            " of the belt: lidar canopy height and the detector's grey canopy view of the same ground."
        )
    else:
        out, layers, key = f"{R}/small-rings", ["air", "mhc", "ombre"], "small-rings-v2"
        rows = stacks()
        intro = (
            "Each row is one 2.6 km tile: the 1936–38 air-photo stack, lidar canopy height and lidar bare ground"
            " (contrast raised) of the same ground."
        )
    os.makedirs(out, exist_ok=True)
    subs = {"__ROWS__": json.dumps(rows), "__BUTTONS__": buttons, "__OLD__": json.dumps(old), "__KEY__": key, "__LAYERS__": json.dumps(layers), "__INTRO__": intro,
            "__N__": str(len(rows)), "__MODE__": mode}  # fmt: skip
    html = HTML
    for k, v in subs.items():
        html = html.replace(k, v)
    open(f"{out}/index.html", "w").write(html)
    print(f"{out}/index.html", len(rows), "tiles")
