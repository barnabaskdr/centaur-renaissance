"""Static review page for the old air photos: each NRCan preview (data/airphoto/), turned north up and cut to the same
ground window as a grey Esri satellite snapshot by boreal_rings.sources.air_photo_alignment, with the 298 rings drawn on
both; the author marks rings he sees on the old photo (localStorage, CSV). Writes results/airphoto-review/. Run from the
probe folder as -m boreal_rings.labelling.air_photo_review_page"""

import csv
import io
import itertools
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from skimage.filters import unsharp_mask
from skimage.transform import rotate

from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon, rings

SRC = Path("data/airphoto")
TILES = Path("data/airphoto/tiles")  # Esri tile cache, frames overlap
OUT = Path("results/airphoto-review")
URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
FRAME_M, N, TILE = 0.23, 1000, 256  # a 9-inch negative: ground side = scale × 0.23 m; snapshot side in px
WINDOW = 0.7  # shown ground window of an aligned frame, as a share of the photo's short side: its evenly lit middle
MAX_SCALE = 25000  # 1:50,000 and smaller frames are too coarse to show a ring (the author, 2026-11-25)
STACK_HALF, STACK_RES, STACK_DISC = 3500.0, 4.0, 0.4  # stack grid half-side and m/px; lit disc radius / short side
STACK_TILES, TILE_HALF = 3, 1300.0  # 3 × 3 tiles of 2.6 km, overlapping by about 270 m
MIN_SCORE, MIN_GAP = 0.45, 0.10  # accept a match at this correlation and lead over the next quarter turn


def _world(lat: float, *, lon: float, z: int) -> tuple[float, float]:
    n = TILE * 2**z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def _tile(z: int, x: int, y: int) -> Image.Image:
    p = TILES / f"{z}_{x}_{y}.jpg"
    if not p.exists():
        req = urllib.request.Request(URL.format(z=z, y=y, x=x), headers={"User-Agent": "ring-check/1"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = r.read()
                Image.open(io.BytesIO(data)).verify()  # a throttled reply is not an image
                tmp = p.with_suffix(f".{os.getpid()}.part")  # parallel processes share the cache
                tmp.write_bytes(data)
                tmp.replace(p)
                break
            except OSError, Image.UnidentifiedImageError:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
    return Image.open(io.BytesIO(p.read_bytes())).convert("RGB")


# Grey N×N snapshot of the square of half-side `half` metres; returns zoom and its world-pixel box.
def _snapshot(lat: float, *, lon: float, half: float, out: Path) -> tuple[int, float, float, float, float]:
    mpp0 = 156543.03 * math.cos(math.radians(lat))
    z = max(z for z in range(10, 18) if 2 * half / (mpp0 / 2**z) <= 2.2 * N)
    dlat, dlon = half / 111320, half / (111320 * math.cos(math.radians(lat)))
    x0, y0 = _world(lat + dlat, lon=lon - dlon, z=z)
    x1, y1 = _world(lat - dlat, lon=lon + dlon, z=z)
    if not out.exists():
        ys, xs = range(int(y0 // TILE), int(y1 // TILE) + 1), range(int(x0 // TILE), int(x1 // TILE) + 1)
        ts = [(x, y) for y in ys for x in xs]
        with ThreadPoolExecutor(8) as ex:
            imgs = dict(zip(ts, ex.map(lambda t: _tile(z, *t), ts), strict=True))
        ox, oy = xs[0] * TILE, ys[0] * TILE
        canvas = Image.new("RGB", (len(xs) * TILE, len(ys) * TILE))
        for (x, y), im in imgs.items():
            canvas.paste(im, (x * TILE - ox, y * TILE - oy))
        box = (round(x0 - ox), round(y0 - oy), round(x1 - ox), round(y1 - oy))
        crop = canvas.crop(box).resize((N, N), Image.Resampling.LANCZOS)
        ImageOps.autocontrast(crop.convert("L"), cutoff=0.5).save(out, quality=85)
    return z, x0, y0, x1, y1


# Resample the photo north up onto the N×N ground window of `side` metres centred on its matched centre.
def _aligned_photo(ph: np.ndarray, *, a: dict, side: float, out: Path) -> None:
    pr = rotate(np.rot90(ph, -a["k"]), a["ang"], resize=False, mode="constant", cval=0)
    h, w = pr.shape
    g = (np.arange(N) + 0.5 - N / 2) * side / N / a["mpp"]
    rr, cc = np.meshgrid(g + (h - 1) / 2, g + (w - 1) / 2, indexing="ij")
    img = ndi.map_coordinates(pr, [rr, cc], order=1, cval=0)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out.with_name(out.stem[:-1] + "r.jpg"), quality=88)
    Image.fromarray((_enhance(img / 255) * 255).astype(np.uint8)).save(out, quality=90)


# Flatten the lens fall-off, smooth the film grain, stretch 0.3–99.7% to full range, sharpen lightly.
def _enhance(a: np.ndarray) -> np.ndarray:
    valid = a > 0.02  # outside the photo's edge the resampling leaves black
    a = ndi.gaussian_filter(a / (ndi.gaussian_filter(a, 120) + 1e-3), 1.2)
    lo, hi = np.percentile(a[valid], [0.3, 99.7])
    return np.clip(unsharp_mask(np.clip((a - lo) / (hi - lo), 0, 1), radius=4, amount=0.3), 0, 1) * valid


# Known rings inside a snapshot, as [x, y, r] shares of its side.
def _circles(rs: list[dict], *, lat: float, lon: float, half: float, z: int, box: tuple) -> list[list[float]]:
    x0, y0, x1, y1 = box
    mpp = 156543.03 * math.cos(math.radians(lat)) / 2**z  # metres per world pixel at this zoom
    out = []
    for g in rs:
        wx, wy = _world(g["lat"], lon=g["lon"], z=z)
        px, py = (wx - x0) / (x1 - x0), (wy - y0) / (y1 - y0)
        if -0.02 < px < 1.02 and -0.02 < py < 1.02:
            out.append([round(px, 4), round(py, 4), round(g["d"] / 2 / mpp / (x1 - x0), 4)])
    return out


# Mean of the members' flattened, z-scored photos on a north-up STACK_RES grid around lat0, lon0; and the count.
def _stack(members: list[tuple[np.ndarray, dict, float, float]], *, lat0: float, lon0: float) -> tuple:
    n = int(2 * STACK_HALF / STACK_RES)
    g = (np.arange(n) + 0.5 - n / 2) * STACK_RES
    east, south = np.meshgrid(g, g)
    acc, cnt = np.zeros((n, n)), np.zeros((n, n))
    for ph, a, latc, lonc in members:
        pr = rotate(np.rot90(ph, -a["k"]), a["ang"], resize=False, mode="constant", cval=0)
        h, w = pr.shape
        flat = pr / (ndi.gaussian_filter(pr, 40) + 1e-3)
        rr = (h - 1) / 2 + (south + (latc - lat0) * M_LAT) / a["mpp"]
        cc = (w - 1) / 2 + (east + (lon0 - lonc) * m_lon(lat0)) / a["mpp"]
        v = ndi.map_coordinates(flat, [rr, cc], order=1, cval=np.nan)
        ok = (np.hypot(rr - (h - 1) / 2, cc - (w - 1) / 2) < STACK_DISC * min(h, w)) & np.isfinite(v)
        acc += np.where(ok, (v - v[ok].mean()) / v[ok].std(), 0)
        cnt += ok
    st = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)
    lo, hi = np.percentile(st[cnt > 0], [0.3, 99.7])
    img = unsharp_mask(np.clip((st - lo) / (hi - lo), 0, 1), radius=3, amount=0.3) * (cnt > 0)
    return np.clip(img, 0, 1), cnt


def main() -> None:
    """Write img/ (old photo and snapshot per frame, and per stack tile) and review.html."""
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    TILES.mkdir(exist_ok=True)
    rs = rings()
    align = json.load(open(SRC / "align.json"))
    frames, members = [], {}
    for r in csv.DictReader(open(SRC / "index.csv")):
        if not r["file"] or not r["lat"] or not (SRC / r["file"]).exists() or int(r["scale"]) > MAX_SCALE:
            continue
        lat, lon, half = float(r["lat"]), float(r["lon"]), int(r["scale"]) * FRAME_M / 2
        key = Path(r["file"]).stem
        a = align.get(key)
        ok = bool(a) and a["score"] >= MIN_SCORE and a["score"] - a["other"] >= MIN_GAP
        if ok:
            ph = np.asarray(Image.open(SRC / r["file"]).convert("L"), float)
            half = WINDOW * min(ph.shape) * a["mpp"] / 2
            lat, lon = lat - a["south"] / 111320, lon + a["east"] / (111320 * math.cos(math.radians(lat)))
            _aligned_photo(ph, a=a, side=2 * half, out=OUT / "img" / f"{key}o.jpg")
            members.setdefault(r["field"], []).append((ph / 255, a, lat, lon))
        else:
            (OUT / "img" / f"{key}o.jpg").write_bytes((SRC / r["file"]).read_bytes())
        (OUT / "img" / f"{key}s.jpg").unlink(missing_ok=True)  # the window moves when the alignment changes
        z, *box = _snapshot(lat, lon=lon, half=half, out=OUT / "img" / f"{key}s.jpg")
        frames.append({"key": key, "field": r["field"], "date": r["date"], "roll": r["roll"], "photo": r["photo"],
                       "scale": int(r["scale"]), "km": round(2 * half / 1000, 1), "aligned": ok,
                       "rings": _circles(rs, lat=lat, lon=lon, half=half, z=z, box=tuple(box)),
                       "lat": lat, "lon": lon, "half": half})  # fmt: skip
        print(key, "aligned" if ok else "nominal", flush=True)
    frames.sort(key=lambda f: (f["field"], f["date"], f["roll"], f["photo"]))
    stacks = []
    for field, ms in sorted(members.items()):
        lat0, lon0 = float(np.mean([m[2] for m in ms])), float(np.mean([m[3] for m in ms]))
        img, cnt = _stack(ms, lat0=lat0, lon0=lon0)
        n = img.shape[0]
        for i, j in itertools.product(range(STACK_TILES), repeat=2):
            south = (i - (STACK_TILES - 1) / 2) * 2 * STACK_HALF / STACK_TILES
            east = (j - (STACK_TILES - 1) / 2) * 2 * STACK_HALF / STACK_TILES
            g = (np.arange(N) + 0.5 - N / 2) * 2 * TILE_HALF / N
            rr, cc = np.meshgrid(n / 2 + (south + g) / STACK_RES, n / 2 + (east + g) / STACK_RES, indexing="ij")
            tile, depth = (ndi.map_coordinates(x, [rr, cc], order=1, cval=0) for x in (img, cnt))
            if (depth >= 2).mean() < 0.3:
                continue  # mostly single-frame or empty ground
            key = f"stack{field}_{i}{j}"
            Image.fromarray((tile * 255).astype(np.uint8)).save(OUT / "img" / f"{key}o.jpg", quality=90)
            lat = lat0 - south / M_LAT
            lon = lon0 + east / m_lon(lat0)
            (OUT / "img" / f"{key}s.jpg").unlink(missing_ok=True)
            z, *box = _snapshot(lat, lon=lon, half=TILE_HALF, out=OUT / "img" / f"{key}s.jpg")
            d = depth[depth > 0]
            stacks.append({"key": key, "field": field, "date": "1936–38", "roll": "", "photo": "", "scale": 25000,
                           "km": round(2 * TILE_HALF / 1000, 1), "aligned": True, "stack": True,
                           "title": f"Field {field} stack, tile {i * STACK_TILES + j + 1}: {len(ms)} frames from"
                           f" 1936–38 averaged, {int(np.median(d))} deep at the median point",
                           "rings": _circles(rs, lat=lat, lon=lon, half=TILE_HALF, z=z, box=tuple(box)), "lat": lat, "lon": lon,
                           "half": TILE_HALF})  # fmt: skip
            print(key, flush=True)
    frames = stacks + frames
    (OUT / "review.html").write_text(PAGE.replace("%FRAMES%", json.dumps(frames)).replace("%N%", str(len(frames))))
    print(f"{len(stacks)} stack tiles, {len(frames) - len(stacks)} frames -> {OUT / 'review.html'}")


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Old Air Photo Rings</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2dfd8;--acc:#2f6f5e;--you:#c2410c}
@media (prefers-color-scheme:dark){:root{--bg:#191917;--fg:#ecebe6;--mut:#a3a29c;--line:#34332f;--acc:#7cc4ad;--you:#fb923c}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1800px;padding:16px}
.f{border-top:1px solid var(--line);padding:12px 0} .m{color:var(--mut)}
.row{display:flex;gap:8px;user-select:none;-webkit-user-select:none}
.box{flex:1;aspect-ratio:1;overflow:hidden;background:#000;position:relative}
.w{position:absolute;inset:0} .w img{width:100%;height:100%;display:block;object-fit:contain} .o img{cursor:crosshair}
.k{position:absolute;border:2px solid #22c55e;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none}
.k.you{border-color:#f97316;pointer-events:auto;cursor:pointer}
button{margin:6px 6px 0 0;padding:5px 10px;border:1px solid var(--line);background:none;color:var(--fg);border-radius:6px}
button.on{background:var(--acc);color:var(--bg)} .ch{color:var(--you);font-weight:600}
.hide .k{display:none} .hidedone .f.done{display:none}
.lg{color:var(--mut);text-align:justify;hyphens:auto} .lg b{color:var(--fg)} .lg ul{margin:4px 0 10px;padding-left:20px}
.sw{display:inline-block;width:14px;height:14px;border-radius:50%;vertical-align:-2px}
#bar{position:sticky;top:0;background:var(--bg);padding:8px 0;z-index:2}
</style></head><body><div id="bar"><b>Rings in the old air photos, %N% frames</b> · <span id="sum"></span> ·
<button id="tg">Hide circles (H)</button> <button id="hd">Hide done</button> <button id="csv">Download CSV</button></div>
<div class="lg"><b>How to read each frame</b>
<ul>
<li><b>Stacks first:</b> the first rows average every aligned 1936–38 frame over a field (up to 8 photos of the
same ground), which cuts the film grain while anything that stayed put, like a ring, adds up. Each tile is about 2.6 km
across; the single frames follow.</li>
<li><b>Left image:</b> NRCan's free preview of the archive photo (about 12 m per pixel; a ring's rim is under 30 m wide,
so only strong rings can show). Most frames are <b>aligned</b>: matched automatically to today's imagery by their rivers,
lakes and burn edges, turned north up and cut to the evenly lit middle, so both images show the same ground; it carries no
markers, so mark only what you see there yourself. It is contrast-enhanced (lens fall-off
flattened, grain smoothed, tones stretched); <b>Original</b> under a frame, or the O key for all frames, shows the
unprocessed preview. A frame the
match was unsure of says <b>not aligned</b>: it shows the whole photo with its unknown rotation (⟲ and ⟳ turn it, and
the turn is remembered for the roll) beside the nominal ground square.</li>
<li><b>Right image:</b> today's Esri satellite photo of the same ground, in grey to match the film, north up, with the
298 known rings in <span class="sw" style="border:2px solid #22c55e"></span> green.</li>
<li><b>Marking:</b> click on the old photo where you see a ring to add an <span class="sw" style="border:2px solid
#f97316"></span> orange circle at the default size; press and drag to its edge for another size; click an orange
circle to remove it. <b>No ring visible</b>, <b>Unsure</b> and <b>Looks right</b> record the frame as looked at. Marks
are saved in this browser; press <b>Download CSV</b> at the end. ↓ or → goes to the next frame, ↑ or ← to the
previous one.</li>
</ul></div>
<div id="list"></div>
<script>
const F=%FRAMES%,K='airphoto-rings-v1',RK='airphoto-rot-v1';
let s={},rot={};try{s=JSON.parse(localStorage.getItem(K)||'{}');rot=JSON.parse(localStorage.getItem(RK)||'{}')}catch(e){}
function save(){try{localStorage.setItem(K,JSON.stringify(s));localStorage.setItem(RK,JSON.stringify(rot))}catch(e){}}
const cur=f=>s[f.key]||{verdict:'',rings:[]};const R=f=>f.aligned?0:(rot[f.roll]??0);
function draw(f){const el=document.getElementById(f.key),c=cur(f),w=el.querySelector('.o .w');
 w.style.transform=`rotate(${R(f)}deg)`;w.querySelectorAll('.k.you').forEach(k=>k.remove());
 c.rings.forEach((r,i)=>{const k=document.createElement('div');k.className='k you';k.style.left=r[0]*100+'%';
  k.style.top=r[1]*100+'%';k.style.width=k.style.height=2*r[2]*100+'%';k.onmousedown=e=>e.stopPropagation();
  k.onclick=e=>{e.stopPropagation();const rs=c.rings.filter((_,j)=>j!==i);set(f,{verdict:rs.length?'ring':'',rings:rs})};
  w.appendChild(k)});
 el.querySelector('.st').innerHTML=c.verdict?`<span class="ch">you: ${c.verdict}${c.rings.length?' ('+c.rings.length+')':''}</span>`
  :'not looked at';
 el.querySelectorAll('button[data-v]').forEach(b=>b.classList.toggle('on',b.dataset.v===c.verdict));
 el.classList.toggle('done',!!c.verdict)}
function set(f,st){s[f.key]=st;save();draw(f);sum()}
function sum(){let rg=0,dn=0;F.forEach(f=>{const c=cur(f);rg+=c.rings.length;if(c.verdict)dn++});
 document.getElementById('sum').textContent=`${rg} rings marked, ${dn} of ${F.length} frames looked at`}
function local(f,w,e){const b=w.parentNode.getBoundingClientRect(),cx=b.left+b.width/2,cy=b.top+b.height/2,a=-R(f)*Math.PI/180;
 const dx=e.clientX-cx,dy=e.clientY-cy;
 return[0.5+(dx*Math.cos(a)-dy*Math.sin(a))/b.width,0.5+(dx*Math.sin(a)+dy*Math.cos(a))/b.height]}
const L=document.getElementById('list');
F.forEach(f=>{const d=document.createElement('div');d.className='f';d.id=f.key;
 d.innerHTML=`${f.stack?`<b>${f.title}</b> <span class="m">`:`<b>${f.date}</b> <span class="m">field ${f.field} · roll ${f.roll} photo ${f.photo} ·
  1:${f.scale.toLocaleString()} · `}about ${f.km} km across · ${f.rings.length} known rings · ${f.aligned?'aligned':'not aligned: north and edges approximate'}</span> · <span class="st"></span>
  <div class="row"><div class="box o"><div class="w"><img class="ph" src="img/${f.key}o.jpg" loading="lazy" draggable="false"></div></div>
  <div class="box s"><div class="w"><img src="img/${f.key}s.jpg" loading="lazy" draggable="false"></div></div></div>
  ${f.aligned?'':'<button data-r="-90">⟲ 90°</button><button data-r="90">⟳ 90°</button><button data-r="180">180°</button>'}
  ${f.aligned&&!f.stack?'<button data-o="1">Original</button>':''}<button data-v="no ring visible">No ring visible</button><button data-v="unsure">Unsure</button>
  <button data-v="looks right">Looks right ✓</button><button data-x="1">Clear</button>`;
 L.appendChild(d);
 [['.s .w','k']].forEach(([q,cl])=>{const w=d.querySelector(q);f.rings.forEach(r=>{
  const k=document.createElement('div');k.className=cl;k.style.left=r[0]*100+'%';k.style.top=r[1]*100+'%';
  k.style.width=k.style.height=Math.max(2*r[2]*100,0.6)+'%';w.appendChild(k)})});
 const ow=d.querySelector('.o .w');ow.querySelector('img').onmousedown=e=>{e.preventDefault();const p=local(f,ow,e);
  const g=document.createElement('div');g.className='k you';g.style.left=p[0]*100+'%';g.style.top=p[1]*100+'%';
  ow.appendChild(g);let r=0.012;const size=()=>{g.style.width=g.style.height=2*r*100+'%'};size();
  const mv=m=>{const q=local(f,ow,m),dd=Math.hypot(q[0]-p[0],q[1]-p[1]);r=dd<0.006?0.012:dd;size()};
  const up=()=>{document.removeEventListener('mousemove',mv);document.removeEventListener('mouseup',up);g.remove();
   const c=cur(f);set(f,{verdict:'ring',rings:[...c.rings,[+p[0].toFixed(4),+p[1].toFixed(4),+r.toFixed(4)]]})};
  document.addEventListener('mousemove',mv);document.addEventListener('mouseup',up)};
 d.querySelectorAll('button[data-r]').forEach(b=>b.onclick=()=>{rot[f.roll]=((R(f)+ +b.dataset.r)%360+360)%360;save();
  F.filter(g=>g.roll===f.roll).forEach(draw)});
 d.querySelectorAll('button[data-v]').forEach(b=>b.onclick=()=>set(f,{verdict:b.dataset.v,
  rings:b.dataset.v==='no ring visible'?[]:cur(f).rings}));
 const ob=d.querySelector('button[data-o]');if(ob)ob.onclick=()=>{const im=d.querySelector('.ph'),raw=im.src.endsWith('o.jpg');
  im.src=`img/${f.key}${raw?'r':'o'}.jpg`;ob.classList.toggle('on',raw)};
 d.querySelector('button[data-x]').onclick=()=>{delete s[f.key];save();draw(f);sum()};
 draw(f)});
sum();
const tg=document.getElementById('tg');function flip(){const h=document.body.classList.toggle('hide');
 tg.textContent=(h?'Show':'Hide')+' circles (H)';tg.classList.toggle('on',h)}
tg.onclick=flip;const hd=document.getElementById('hd');
hd.onclick=()=>hd.classList.toggle('on',document.body.classList.toggle('hidedone'));
function go(k){const vs=[...L.children].filter(x=>x.offsetParent!==null);if(!vs.length)return;
 let i=0;vs.forEach((x,j)=>{if(Math.abs(x.getBoundingClientRect().top)<Math.abs(vs[i].getBoundingClientRect().top))i=j});
 vs[Math.max(0,Math.min(vs.length-1,i+k))].scrollIntoView({block:'start'})}
document.addEventListener('keydown',e=>{if(e.key==='h'||e.key==='H')flip();
 if(e.key==='o'||e.key==='O')document.querySelectorAll('button[data-o]').forEach(b=>b.click());
 const k={ArrowDown:1,ArrowRight:1,ArrowUp:-1,ArrowLeft:-1}[e.key];if(k){e.preventDefault();go(k)}});
document.getElementById('csv').onclick=()=>{const rows=[['frame','date','roll','photo','verdict','aligned','lat','lon','diameter_m','rotation_deg','x','y','r']];
 const geo=(f,r)=>f.aligned?[(f.lat-(2*r[1]-1)*f.half/111320).toFixed(5),(f.lon+(2*r[0]-1)*f.half/(111320*Math.cos(f.lat*Math.PI/180))).toFixed(5),Math.round(4*r[2]*f.half)]:['','',''];
 F.forEach(f=>{const c=cur(f);if(!c.rings.length)rows.push([f.key,f.date,f.roll,f.photo,c.verdict,+f.aligned,'','','',R(f),'','','']);
  c.rings.forEach(r=>rows.push([f.key,f.date,f.roll,f.photo,c.verdict,+f.aligned,...geo(f,r),R(f),...r]))});
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\\n')],{type:'text/csv'}));
 a.download='airphoto-rings.csv';a.click()};
</script></body></html>"""

if __name__ == "__main__":
    main()
