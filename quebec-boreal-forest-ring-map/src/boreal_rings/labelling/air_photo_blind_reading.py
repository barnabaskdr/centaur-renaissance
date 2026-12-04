"""Blind reading of the 1936–38 air-photo stacks (prereg.md B0): cut each field's averaged stack into 1.2 km tiles, turn
and mirror each at random, shuffle them under random names, and score readers' marks against the 298 rings with a
tile-symmetry null. A reader check does the same on today's Esri imagery blurred to the previews' resolution.
Run from the probe folder as -m boreal_rings.labelling.air_photo_blind_reading build | score <set> <arm> <marks.csv>...
"""

import base64
import csv
import itertools
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from boreal_rings.labelling.air_photo_review_page import (
    FRAME_M,
    MAX_SCALE,
    MIN_GAP,
    MIN_SCORE,
    SRC,
    STACK_HALF,
    STACK_RES,
    _snapshot,
    _stack,
)
from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon, rings

SEED = 20261125
TILE_M, PX, GRID = 1200.0, 512, 5  # tile side, shown pixels, tiles per stack side (6 km of the 7 km stack)
MIN_VALID = 0.5  # keep a tile when at least half its ground lies under two or more frames
PREVIEW_M = 12.0  # the previews' ground pixel; the check imagery is blurred to it
HIT = 0.5  # a mark hits a ring when its centre lies within HIT ring radii of the ring's centre
CHECK_RECALL, MIN_HITS, ALPHA, PERMS = 0.30, 5, 0.01, 10_000
KEY = Path("work/airphoto-blind")  # tile keys and scores, never shown to a reader
READ = Path("results/airphoto-blind")  # what readers see: tiles and the rating page
INSTRUCTION = ("Each image is a {m:,} m square of forest seen from above on an old black-and-white air photo, in no "
               "fixed orientation; black areas are outside the photos. Mark each circle or ring of contrasting forest, "
               "50–800 m across, with its center and diameter.")  # fmt: skip


# Aligned 1936–38 frames per field, as boreal_rings.labelling.air_photo_review_page stacks them.
def _members() -> dict[str, list]:
    align, out = json.load(open(SRC / "align.json")), {}
    for r in csv.DictReader(open(SRC / "index.csv")):
        if not r["file"] or not r["lat"] or not (SRC / r["file"]).exists() or int(r["scale"]) > MAX_SCALE:
            continue
        a = align.get(Path(r["file"]).stem)
        if not a or a["score"] < MIN_SCORE or a["score"] - a["other"] < MIN_GAP or not r["date"].startswith("193"):
            continue
        ph = np.asarray(Image.open(SRC / r["file"]).convert("L"), float) / 255
        lat = float(r["lat"]) - a["south"] / 111320
        lon = float(r["lon"]) + a["east"] / (111320 * math.cos(math.radians(float(r["lat"]))))
        out.setdefault(r["field"], []).append((ph, a, lat, lon))
    if not FRAME_M:
        raise ValueError("failed check: FRAME_M")  # the stack geometry follows air_photo_review_page
    return out


# South and east offsets (m from the stack centre) of a north-up PX × PX tile's pixel centres.
def _grid(n: int, *, south: float, east: float) -> tuple[np.ndarray, np.ndarray]:
    g = (np.arange(n) + 0.5 - n / 2) * TILE_M / n
    return np.meshgrid(south + g, east + g, indexing="ij")


def _turn(a: np.ndarray, *, k: int, flip: bool) -> np.ndarray:
    a = np.rot90(a, k)
    return a[:, ::-1] if flip else a


# The tile with a pixel ruler in a margin, so a model reader can give coordinates.
def _ruled(img: np.ndarray) -> Image.Image:
    m = 28
    im = Image.new("L", (PX + 2 * m, PX + 2 * m), 255)
    im.paste(Image.fromarray(img), (m, m))
    d = ImageDraw.Draw(im)
    for v in range(0, PX + 1, 32):
        big = v % 128 == 0
        for a, b in (((m + v, m - (8 if big else 4)), (m + v, m)), ((m - (8 if big else 4), m + v), (m, m + v))):
            d.line([a, b], fill=0)
        if big:
            d.text((m + v - 8, 2), str(v), fill=0)
            d.text((0, m + v - 5), str(v), fill=0)
    return im


def build() -> None:
    """Write the tiles for both sets, their keys, the model prompts and the human rating page."""
    rng = random.Random(SEED)
    members, rs = _members(), rings()
    KEY.mkdir(parents=True, exist_ok=True)
    tiles: list[dict] = []
    for field, ms in sorted(members.items()):
        lat0, lon0 = float(np.mean([m[2] for m in ms])), float(np.mean([m[3] for m in ms]))
        img, cnt = _stack(ms, lat0=lat0, lon0=lon0)
        n = img.shape[0]
        for i, j in itertools.product(range(GRID), repeat=2):
            south, east = ((v - (GRID - 1) / 2) * TILE_M for v in (i, j))
            ss, ee = _grid(PX, south=south, east=east)
            rr, cc = n / 2 + ss / STACK_RES, n / 2 + ee / STACK_RES
            depth = ndi.map_coordinates(cnt, [rr, cc], order=0, cval=0)
            if (depth >= 2).mean() < MIN_VALID:
                continue
            ph = ndi.map_coordinates(img, [rr, cc], order=1, cval=0) * (depth >= 2)
            lat, lon = lat0 - south / M_LAT, lon0 + east / m_lon(lat0)
            tiles.append({"field": field, "i": i, "j": j, "lat0": lat0, "lon0": lon0, "south": south, "east": east,
                          "lat": lat, "lon": lon, "photo": ph, "valid": depth >= 2})  # fmt: skip
    if not STACK_HALF * 2 >= GRID * TILE_M:
        raise ValueError("failed check: STACK_HALF * 2 >= GRID * TILE_M")
    for t in tiles:  # today's imagery over the same ground, grey, blurred to the previews' pixel
        p = KEY / "esri" / f"{t['field']}{t['i']}{t['j']}.jpg"
        p.parent.mkdir(exist_ok=True)
        _snapshot(t["lat"], lon=t["lon"], half=TILE_M / 2, out=p)
        e = np.asarray(Image.open(p).convert("L").resize((PX, PX), Image.Resampling.LANCZOS), float) / 255
        e = ndi.gaussian_filter(e, PREVIEW_M / 2.355 / (TILE_M / PX))
        lo, hi = np.percentile(e[t["valid"]], [0.3, 99.7])
        t["check"] = np.clip((e - lo) / (hi - lo), 0, 1) * t["valid"]
    keys = {}
    for s, src in (("main", "photo"), ("check", "check")):
        order = list(range(len(tiles)))
        rng.shuffle(order)
        out = READ / s
        out.mkdir(parents=True, exist_ok=True)
        for n_, ix in enumerate(order):
            t, name = tiles[ix], f"{s}-{n_ + 1:03d}"
            k, flip = rng.randrange(4), rng.random() < 0.5
            ss, ee = _grid(PX, south=t["south"], east=t["east"])
            shown = (_turn(t[src], k=k, flip=flip) * 255).astype(np.uint8)
            Image.fromarray(shown).save(out / f"{name}.jpg", quality=92)
            _ruled(shown).save(out / f"{name}-ruled.png")
            ok = _turn(t["valid"], k=k, flip=flip)
            lat = t["lat0"] - _turn(ss, k=k, flip=flip) / M_LAT
            lon = t["lon0"] + _turn(ee, k=k, flip=flip) / m_lon(t["lat0"])
            np.savez_compressed(KEY / f"{name}.npz", lat=lat, lon=lon, valid=ok)
            keys[name] = {"field": t["field"], "tile": f"{t['i']}{t['j']}", "k": k, "flip": flip}
        (out / "PROMPT.md").write_text(_prompt(s, n=len(order)))
    json.dump(keys, open(KEY / "keys.json", "w"), indent=1)
    names = sorted(n for n in keys if n.startswith("main"))  # the page embeds its tiles, so it travels as one file
    imgs = {
        n: "data:image/jpeg;base64," + base64.b64encode((READ / "main" / f"{n}.jpg").read_bytes()).decode()
        for n in names
    }
    (READ / "rate.html").write_text(PAGE.replace("%NAMES%", json.dumps(names)).replace("%IMGS%", json.dumps(imgs)).replace("%INSTR%", INSTRUCTION.format(
        m=int(TILE_M))).replace("%PX%", str(PX)))  # fmt: skip
    inside = {s: _inside(rs, s=s) for s in ("main", "check")}
    print(
        f"{len(tiles)} tiles ({', '.join(f'{f}: {sum(t["field"] == f for t in tiles)}' for f in sorted(members))});"
        f" {len(inside['main'])} known rings centred on valid ground -> {READ}"
    )


def _prompt(s: str, *, n: int) -> str:
    return (
        f"# Ring reading\n\n{INSTRUCTION.format(m=int(TILE_M))}\n\nThere are {n} images in this folder, "
        f"`{s}-001-ruled.png` to `{s}-{n:03d}-ruled.png`, each {PX} × {PX} pixels with a pixel ruler in its margin "
        f"(the image itself starts at the ruler's 0). Look at every image once, in order. Write `marks.csv` in this "
        f"folder with the header `tile,x,y,diameter_px` and one row per circle you mark (x to the right, y down, "
        f"in the ruler's pixels), and a row `tile,,,` for an image where you mark none. Read nothing outside this "
        f"folder.\n"
    )


def _pixels(name: str) -> dict:
    return dict(np.load(KEY / f"{name}.npz"))


# Rings whose centre lies on valid ground of some tile of the set.
def _inside(rs: list[dict], *, s: str) -> set[int]:
    out = set()
    for name in json.load(open(KEY / "keys.json")):
        if not name.startswith(s):
            continue
        p = _pixels(name)
        for ix, r in enumerate(rs):
            d = np.hypot((p["lat"] - r["lat"]) * M_LAT, (p["lon"] - r["lon"]) * m_lon(r["lat"]))
            y, x = np.unravel_index(np.argmin(d), d.shape)
            if d[y, x] < TILE_M / PX and p["valid"][y, x]:
                out.add(ix)
    return out


# Rings hit: a mark on valid ground within 0.5 radii of a ring's centre hits the nearest ring, in radii.
def _hits(marks: list[tuple[str, float, float]], *, pix: dict, rs: list[dict]) -> set[int]:
    lat_r, lon_r = np.array([r["lat"] for r in rs]), np.array([r["lon"] for r in rs])
    rad = np.array([r["d"] / 2 for r in rs])
    got = set()
    for name, x, y in marks:
        p = pix[name]
        yi, xi = min(PX - 1, max(0, int(y))), min(PX - 1, max(0, int(x)))
        if not p["valid"][yi, xi]:
            continue
        la, lo = p["lat"][yi, xi], p["lon"][yi, xi]
        d = np.hypot((lat_r - la) * M_LAT, (lon_r - lo) * m_lon(la)) / rad
        if d.min() <= HIT:
            got.add(int(d.argmin()))
    return got


# Mark position under symmetry g (1-7) of the square tile about its centre; quarter turns, then a mirror.
def _dihedral(x: float, *, y: float, g: int) -> tuple[float, float]:
    for _ in range(g % 4):
        x, y = PX - y, x
    return (PX - x, y) if g >= 4 else (x, y)


# Each ring's first control circle in trough.csv: same size, 600-1,500 m away, clear of every ring.
def _placebo() -> list[dict]:
    out: dict[str, dict] = {}
    for r in csv.DictReader(open("results/trough.csv")):
        if r["kind"] == "control" and r["ring"] not in out:
            out[r["ring"]] = {"lat": float(r["lat"]), "lon": float(r["lon"]), "d": float(r["d"])}
    return list(out.values())


def score(s: str, reader: str, *paths: str) -> None:
    """Sum over readers of distinct rings hit less placebo controls hit, against random symmetries of each tile."""
    rs, ctl = rings(), _placebo()
    inside = _inside(rs, s=s)
    pix = {n: _pixels(n) for n in json.load(open(KEY / "keys.json")) if n.startswith(s)}
    per = []
    for path in paths:
        rows = list(csv.DictReader(open(path)))
        if not {r["tile"] for r in rows} <= set(pix):
            raise ValueError(f"unknown tiles in {path}")
        per.append([(r["tile"], float(r["x"]), float(r["y"])) for r in rows if r.get("x")])
    hits = [_hits(m, pix=pix, rs=rs) for m in per]
    union = set().union(*hits)
    stat = sum(len(h) - len(_hits(m, pix=pix, rs=ctl)) for h, m in zip(hits, per, strict=True))
    rng = np.random.default_rng(SEED)
    spots = {n: np.argwhere(p["valid"]) for n, p in pix.items()}
    names = sorted(pix)
    null = np.empty(PERMS, int)
    for b in range(PERMS):
        g = dict(zip(names, rng.integers(1, 8, len(names)).tolist(), strict=True))
        total = 0
        for marks in per:
            moved = []
            for n, x, y in marks:
                mx, my = _dihedral(x, y=y, g=g[n])
                if not pix[n]["valid"][min(PX - 1, max(0, int(my))), min(PX - 1, max(0, int(mx)))]:
                    yy, xx = spots[n][rng.integers(len(spots[n]))]
                    mx, my = xx + 0.5, yy + 0.5
                moved.append((n, mx, my))
            total += len(_hits(moved, pix=pix, rs=rs)) - len(_hits(moved, pix=pix, rs=ctl))
        null[b] = total
    p = (1 + int((null >= stat).sum())) / (1 + PERMS)
    rec = len(union & inside) / max(1, len(inside))
    res = {"set": s, "reader": reader, "readers": len(paths), "tiles": len(pix), "marks": sum(map(len, per)),
           "per_reader": [len(h) for h in hits], "placebo": [len(_hits(m, pix=pix, rs=ctl)) for m in per], "statistic": stat, "rings_hit": len(union),
           "rings_inside": len(inside), "recall": round(rec, 3), "null_mean": round(float(null.mean()), 2),
           "null_p99": int(np.percentile(null, 99)), "p": round(p, 5)}  # fmt: skip
    if s == "check":
        res["check_passes"] = rec >= CHECK_RECALL
    else:
        res["line_passes"] = len(union) >= MIN_HITS and p < ALPHA
    out = KEY / f"score-{s}-{reader}.json"
    json.dump(res | {"hit": sorted(union)}, open(out, "w"), indent=1)
    print(json.dumps(res))


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Old Photo Circles</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2dfd8;--acc:#2f6f5e}
@media (prefers-color-scheme:dark){:root{--bg:#191917;--fg:#ecebe6;--mut:#a3a29c;--line:#34332f;--acc:#7cc4ad}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:760px;padding:16px}
.box{position:relative;width:100%;aspect-ratio:1;background:#000;user-select:none;-webkit-user-select:none;touch-action:none}
.box img{width:100%;height:100%;display:block;cursor:crosshair}
.k{position:absolute;border:2px solid #f97316;border-radius:50%;transform:translate(-50%,-50%);cursor:pointer}
button{margin:6px 6px 0 0;padding:6px 12px;border:1px solid var(--line);background:none;color:var(--fg);border-radius:6px}
button.on{background:var(--acc);color:var(--bg)} .m{color:var(--mut)} p{text-align:justify;hyphens:auto}
</style></head><body>
<h1>Circles in old air photos</h1>
<p>%INSTR% Press on a circle's center and drag to its edge, then let go. Click an orange circle to remove it. Press
<b>None here</b> for an image without circles. Marks stay in this browser. When you reach the end, press
<b>Download CSV</b> and send the file back.</p>
<p><label>Your name or initials: <input id="who" size="12"></label></p>
<div><b id="pos"></b> <span class="m" id="sum"></span></div>
<div class="box" id="box"><img id="im" draggable="false"></div>
<button id="prev">← Previous</button><button id="none">None here</button><button id="next">Next →</button>
<button id="csv">Download CSV</button>
<script>
const N=%NAMES%,IMG=%IMGS%,PX=%PX%,K='old-photo-circles-v1';let s={},i=0;
try{s=JSON.parse(localStorage.getItem(K)||'{}');i=+(localStorage.getItem(K+'i')||0)}catch(e){}
const box=document.getElementById('box'),im=document.getElementById('im'),who=document.getElementById('who');
try{who.value=localStorage.getItem(K+'w')||''}catch(e){}
who.oninput=()=>{try{localStorage.setItem(K+'w',who.value)}catch(e){}};
function save(){try{localStorage.setItem(K,JSON.stringify(s));localStorage.setItem(K+'i',i)}catch(e){}}
function draw(){const n=N[i],c=s[n];im.src=IMG[n];box.querySelectorAll('.k').forEach(k=>k.remove());
 (c&&c.m||[]).forEach((r,j)=>{const k=document.createElement('div');k.className='k';k.style.left=r[0]/PX*100+'%';
  k.style.top=r[1]/PX*100+'%';k.style.width=k.style.height=r[2]/PX*100+'%';
  k.onpointerdown=e=>e.stopPropagation();k.onclick=()=>{c.m.splice(j,1);save();draw()};box.appendChild(k)});
 document.getElementById('none').classList.toggle('on',!!c&&!c.m.length);
 document.getElementById('pos').textContent=`Image ${i+1} of ${N.length}`;
 document.getElementById('sum').textContent=`· ${Object.keys(s).length} looked at`}
function at(e){const b=box.getBoundingClientRect();return[(e.clientX-b.left)/b.width*PX,(e.clientY-b.top)/b.height*PX]}
im.onpointerdown=e=>{e.preventDefault();const p=at(e),g=document.createElement('div');g.className='k';
 g.style.left=p[0]/PX*100+'%';g.style.top=p[1]/PX*100+'%';box.appendChild(g);let d=24;
 const size=()=>{g.style.width=g.style.height=d/PX*100+'%'};size();
 const mv=m=>{const q=at(m);d=Math.max(12,2*Math.hypot(q[0]-p[0],q[1]-p[1]));size()};
 const up=()=>{removeEventListener('pointermove',mv);removeEventListener('pointerup',up);
  const n=N[i];s[n]=s[n]||{m:[]};s[n].m.push([+p[0].toFixed(1),+p[1].toFixed(1),+d.toFixed(1)]);save();draw()};
 addEventListener('pointermove',mv);addEventListener('pointerup',up)};
document.getElementById('none').onclick=()=>{s[N[i]]={m:[]};save();draw()};
const go=k=>{const n=N[i];if(!s[n]){s[n]={m:[]}}i=Math.max(0,Math.min(N.length-1,i+k));save();draw();scrollTo(0,0)};
document.getElementById('prev').onclick=()=>go(-1);document.getElementById('next').onclick=()=>go(1);
addEventListener('keydown',e=>{if(e.target===who)return;if(e.key==='ArrowRight')go(1);if(e.key==='ArrowLeft')go(-1)});
document.getElementById('csv').onclick=()=>{const rows=[['tile','x','y','diameter_px']];
 N.forEach(n=>{const c=s[n];if(!c)return;if(!c.m.length)rows.push([n,'','','']);c.m.forEach(r=>rows.push([n,...r]))});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\\n')],
  {type:'text/csv'}));a.download='circles-'+(who.value||'reader').replace(/\\W+/g,'_')+'.csv';a.click()};
draw();
</script></body></html>"""

if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]](*sys.argv[2:])
