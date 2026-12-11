"""Sweep Quebec's lidar canopy for unseen ring clusters (probe.md, frozen 2026-11-29): 2.5 km cells no earlier view
covered, resnet_census.py's ResNet fitted on every census view at its CV threshold, sites ranked by detections nearby.
Usage: lidar_cluster_sweep.py grid | fetch | train | score | densify | shortlist (from the probe folder; fetch, score
resume)"""

import csv
import glob
import io
import json
import math
import os
import sys
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from httpx import Client, HTTPError
from PIL import Image, ImageFilter
from pyproj import Transformer
from scipy import fft
from scipy.ndimage import maximum_filter
from shapely import STRtree, points
from shapely.geometry import shape

from boreal_rings.detectors import resnet_census as backbone
from boreal_rings.detectors.annulus_cnn_census import (
    HALF_KM,
    MIN_SCORE,
    PAD,
    PEAKS,
    PX_M,
    RADII,
    N,
    _kernel,
    _prepare,
    _train_rows,
)
from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon, rings
from boreal_rings.views import ontario_block_views as ontario_views

BOX = (49.0, 50.5, -79.52, -76.0)  # lat, lat, lon, lon: the Quebec Clay Belt around both ring fields, every cell
FILL_AT = 2  # a sparse cell with this many kept detections gets its skipped neighbours filled in (densify)
QC_WEST = -79.52  # the Quebec–Ontario border at the ring belt; Ontario cells lie west of it
ON_BELT, ON_STEP = (48.0, 51.0, -85.0, QC_WEST), 3  # Ontario: STEP inside the Clay Belt's half, ON_STEP outside
ON_TILES = "results/sweep-lidar/ontario-tiles.json"  # FRI_CHM_SPL catalog names
ON_STOPS, ON_RAMP = (
    np.array([0.0, 5.0, 15.0, 25.0]),
    np.array([[255, 255, 255], [150, 150, 150], [240, 150, 40], [230, 80, 170]], float),
)  # ontario_views.colour()'s ramp
STEP = 2  # outside BOX, every STEP-th cell each way (5 km apart): a field of several km still holds sampled cells
LAT0, SIDE = 49.8, 2 * HALF_KM * 1000  # one lattice of census-sized views
SEEN_M = 2500.0  # a cell is skipped if its centre is this close to an earlier Quebec view's centre or a known ring
THRESHOLD = json.load(open("work/backbone_dev.json"))["threshold"]  # 0.95 when frozen
PRE = 0.8  # one-rotation pre-filter: a four-rotation mean >= 0.95 needs every rotation >= 0.8, so this loses nothing
TOP, APART_M, SITE_M = 100, 5000.0, 4000.0  # shortlist size, spacing, and the radius a site sums detections over
OUT = "results/sweep-lidar"
CELLS, WEIGHTS = f"{OUT}/cells.json", f"{OUT}/backbone-all.pt"
WMS = ("https://geoegl.msp.gouv.qc.ca/ws/mffpecofor.fcgi?service=WMS&version=1.3.0&request=GetMap&format=image/png"
       "&layers=lidar_mhc&styles=&crs=EPSG:4326&width=1000&height=1000&bbox=")  # fmt: skip
BUDGET_S = int(
    os.environ.get("SWEEP_BUDGET_S", 25 * 60)
)  # one fetch or score call stops after this and resumes on the next


def _seen() -> list[tuple[float, float]]:
    pts = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open("data/priors.csv"))]
    for f in glob.glob("data/new-views*.json"):
        pts += [(v["lat"], v["lon"]) for v in json.load(open(f)) if "lat" in v]
    pts += [(r["lat"], r["lon"]) for r in rings()]
    pts += [
        (float(m["lat"]), float(m["lon"]))
        for f in ("data/airphoto/marks-small-2026-11-29.csv", "data/airphoto/marks-hunt-2026-11-29.csv")
        for m in csv.DictReader(open(f))
    ]
    return pts


def _quebec() -> tuple[tuple[float, float, float, float], Callable[[float, float], bool]]:
    polys = [shape(f["geometry"]) for f in json.load(open("data/lidar-index.geojson"))["features"]]
    tree = STRtree(polys)
    box = tuple(f(g.bounds[k] for g in polys) for k, f in ((0, min), (1, min), (2, max), (3, max)))
    return box, lambda lat, lon: bool(len(tree.query(points(lon, lat), predicate="intersects")))


# Ontario's 1 km canopy tiles, named 1kmZ{zone}{easting/100 m:4}{northing/100 m:5}{year}L_Canopy.
def _ontario() -> tuple[tuple[float, float, float, float], Callable[[float, float], bool]]:
    tiles = {(int(t[4:6]), int(t[6:10]) // 10, int(t[10:15]) // 10) for t in json.load(open(ON_TILES))}
    to = {z: Transformer.from_crs(4326, 32600 + z, always_xy=True) for z in {z for z, _, _ in tiles}}

    def covered(lat: float, lon: float) -> bool:
        z = math.floor((lon + 180) / 6) + 1
        if z not in to or lon > QC_WEST:
            return False
        e, n = to[z].transform(lon, lat)
        return (z, int(e // 1000), int(n // 1000)) in tiles

    return (-95.2, 41.6, QC_WEST, 57.0), covered


def _lattice(keep: Callable[[int, int, float, float], bool], *, src: str = "qc") -> list[dict]:
    (w, s, e, n), covered = _quebec() if src == "qc" else _ontario()
    seen = np.array([(a * M_LAT, b * m_lon(LAT0)) for a, b in _seen()])
    cells = []
    for cy in range(math.floor(s * M_LAT / SIDE), math.ceil(n * M_LAT / SIDE)):
        for cx in range(math.floor(w * m_lon(LAT0) / SIDE), math.ceil(e * m_lon(LAT0) / SIDE)):
            lat, lon = (cy + 0.5) * SIDE / M_LAT, (cx + 0.5) * SIDE / m_lon(LAT0)
            if not keep(cy, cx, lat, lon):
                continue
            if np.hypot(*(seen - (lat * M_LAT, lon * m_lon(LAT0))).T).min() < SEEN_M:
                continue
            if covered(lat, lon):
                cells.append({"key": f"r{cy}c{cx}", "lat": round(lat, 5), "lon": round(lon, 5), "src": src})
    return cells


def _dense(lat: float, *, lon: float) -> bool:
    return BOX[0] <= lat <= BOX[1] and BOX[2] <= lon <= BOX[3]


def _save(cells: list[dict]) -> None:
    json.dump(cells, open(f"{CELLS}.tmp", "w"))
    os.replace(f"{CELLS}.tmp", CELLS)  # running fetch and score calls reread the file


def grid() -> None:
    """Write the lattice cells on Quebec lidar away from earlier views: all in BOX, every STEP-th elsewhere."""
    cells = _lattice(lambda cy, cx, lat, lon: _dense(lat, lon=lon) or not (cy % STEP or cx % STEP))
    os.makedirs(OUT, exist_ok=True)
    json.dump(cells, open(CELLS, "w"))
    print(f"✅ {len(cells)} cells")


def grid_on() -> None:
    """Add Ontario's lidar cells: every STEP-th in ON_BELT, every ON_STEP-th elsewhere."""
    have = json.load(open(CELLS))
    keys = {c["key"] for c in have}

    def keep(cy: int, cx: int, lat: float, lon: float) -> bool:
        k = STEP if ON_BELT[0] <= lat <= ON_BELT[1] and ON_BELT[2] <= lon <= ON_BELT[3] else ON_STEP
        return not (cy % k or cx % k)

    new = [c for c in _lattice(keep, src="on") if c["key"] not in keys]
    _save(have + new)
    print(f"✅ {len(new)} Ontario cells")


def densify() -> None:
    """Add the skipped neighbours of every sparse cell with at least FILL_AT kept detections, for fetch and score."""
    cells = json.load(open(CELLS))
    have = {c["key"] for c in cells}
    hits = set()
    for line in open(f"{OUT}/scores.jsonl"):
        r = json.loads(line)
        cy, cx = (int(v) for v in r["key"][1:].split("c"))
        lat, lon = (cy + 0.5) * SIDE / M_LAT, (cx + 0.5) * SIDE / m_lon(LAT0)
        if len(r["dets"]) >= FILL_AT and not _dense(lat, lon=lon):
            k = 1 if lon > QC_WEST else ON_STEP // 2 + 1  # an ON_STEP lattice leaves up to two cells between samples
            hits |= {(cy + a, cx + b) for a in range(-k, k + 1) for b in range(-k, k + 1)}
    new = [c for src in ("qc", "on") for c in _lattice(lambda cy, cx, lat, lon: (cy, cx) in hits, src=src)]
    new = [c for c in new if c["key"] not in have]
    _save(cells + new)
    print(f"✅ {len(hits) // 9} sparse hits, {len(new)} neighbour cells added")


def _path(key: str) -> str:
    return f"{OUT}/h/{key.split('c')[0]}/{key}.png"  # one folder per lattice row keeps folders small


def _fetch(c: dict) -> str:
    dl, dx = HALF_KM / 111.2, HALF_KM / (111.2 * math.cos(math.radians(c["lat"])))
    u = WMS + f"{c['lat'] - dl},{c['lon'] - dx},{c['lat'] + dl},{c['lon'] + dx}"
    d = b""
    for wait in (5, 30, 120, 0):
        try:
            d = urllib.request.urlopen(u, timeout=180).read()
            break
        except OSError:
            if not wait:
                raise
            time.sleep(wait)
    return _render(c, a=np.asarray(Image.open(io.BytesIO(d)).convert("RGBA")).astype(float))


def _fetch_on(c: dict) -> str:
    client = Client(timeout=300, headers={"User-Agent": "centaur-renaissance-research/0.1 (research probe)"})
    h = None
    for wait in (10, 60, 0):
        try:
            h = ontario_views._export(client=client, v=c)
            break
        except HTTPError:
            if not wait:
                return "failed"  # no marker written, so the next fetch call retries the cell
            time.sleep(wait)
    if h is None or h.shape != (N, N):
        return _render(c, a=np.zeros((N, N, 4)))
    ok = h > ontario_views.NODATA / 2
    if (
        ok.mean() < 0.5
        or ontario_views._tiled(q=np.where(ok, np.clip(np.round(h * 8), 0, 254), 255).astype(np.uint8))
        >= ontario_views.TILED
    ):
        return _render(c, a=np.zeros((N, N, 4)))  # half empty, or the server's repeated-strip fault: skipped
    rgb = np.stack([np.interp(np.clip(h, 0, 25), ON_STOPS, ON_RAMP[:, k]) for k in range(3)], -1)
    return _render(c, a=np.dstack([rgb, np.where(ok, 255.0, 0.0)]))  # Quebec's colour ramp, so the proxy matches


def proxy(a: np.ndarray) -> Image.Image | None:
    """Turn an RGBA canopy-height render into the detector's grey canopy view, or None where it has no lidar."""
    rgb = a[..., :3]  # lidar_canopy_views.py's canopy proxy, the census views' preprocessing
    h = np.clip(1 - rgb.mean(-1) / 255 + (rgb.max(-1) - rgb.min(-1)) / 255, 0, 1.5)
    h[a[..., 3] < 10] = 0
    if h.max() == 0:
        return None
    g = np.asarray(Image.fromarray((h / 1.5 * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))).astype(float)
    lo, hi = np.percentile(g, [2, 98])
    return Image.fromarray((np.clip((g - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8))


def _render(c: dict, *, a: np.ndarray) -> str:
    os.makedirs(os.path.dirname(_path(c["key"])), exist_ok=True)
    g = proxy(a)
    (g or Image.new("L", (1, 1))).save(_path(c["key"]))  # no lidar: a 1-px marker so the fetch is not repeated
    return "ok" if g else "empty"


def fetch(src: str = "qc") -> None:
    """Fetch and preprocess every cell of SRC (qc or on) not yet on disk, for at most BUDGET_S."""
    todo = [c for c in json.load(open(CELLS)) if c.get("src", "qc") == src and not os.path.exists(_path(c["key"]))]
    t0, done = time.time(), 0
    one, workers = (_fetch, 8) if src == "qc" else (_fetch_on, 4)  # Ontario: 16 at once drew HTTP 500s after 60 s
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(todo), 5 * workers):
            list(ex.map(one, todo[i : i + 5 * workers]))
            done += len(todo[i : i + 5 * workers])
            if time.time() - t0 > BUDGET_S:
                break
    print(f"{'✅' if done == len(todo) else '⏳'} fetched {done} of {len(todo)} left, {time.time() - t0:.0f} s")


def train() -> None:
    """Fit resnet_census.py's net on every census view (training and held-out), as its test fit but on all of them."""
    dets, rs, views, imgs = _prepare("data/split-r2.yaml", cands_path="cands-all.json")
    pos, neg = _train_rows(dets, rings=rs, views=views, dots=set(imgs))
    print(f"🧠 {len(pos)} positive, {len(neg)} negative chips")
    torch.save(backbone._fit(pos, neg, imgs).state_dict(), WEIGHTS)


_KS: list = []


# annulus_cnn_census.py's cands() on one view: up to PEAKS dark-rim annulus peaks.
def _cands(key: str) -> tuple[str, list[dict]]:
    if not _KS:
        for r in RADII:
            w = max(4.0, 0.08 * r)
            _KS.append(
                (_kernel(r - w, r1=r + w), _kernel(r - 3 * w, r1=r - 1.5 * w), _kernel(r + 1.5 * w, r1=r + 3 * w))
            )
    g = np.zeros((PAD, PAD), np.float32)
    g[:N, :N] = np.asarray(Image.open(_path(key)).convert("L")).astype(np.float32) / 255
    G = fft.rfft2(g, workers=4)
    best, rad = np.full((N, N), -1.0, np.float32), np.zeros((N, N), np.float32)
    for r, (kr, ki, ko) in zip(RADII, _KS, strict=False):
        ring, inner, outer = (fft.irfft2(G * k, s=g.shape, workers=4)[:N, :N] for k in (kr, ki, ko))
        sc = np.minimum(inner, outer) - ring
        upd = sc > best
        best[upd], rad[upd] = sc[upd], r
    ys, xs = np.nonzero((best == maximum_filter(best, size=9)) & (best > MIN_SCORE))
    top = sorted(zip(ys, xs, strict=False), key=lambda q: -best[q])[:PEAKS]
    return key, [{"dot": key, "x": int(x), "y": int(y), "r": float(rad[y, x])} for y, x in top]


def _keep(c: dict, *, dets: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["p"]):
        if d["p"] >= THRESHOLD and all(
            math.hypot(d["x"] - k["x"], d["y"] - k["y"]) > max(d["r"], k["r"]) for k in kept
        ):
            kept.append(d)
    dl, dx = HALF_KM / 111.2, HALF_KM / (111.2 * math.cos(math.radians(c["lat"])))
    return [{"lat": round(c["lat"] + dl - d["y"] / N * 2 * dl, 5), "lon": round(c["lon"] - dx + d["x"] / N * 2 * dx, 5),
             "d": round(2 * d["r"] * PX_M), "p": round(d["p"], 4)} for d in kept]  # fmt: skip


def score() -> None:
    """Score each fetched, unscored cell: threaded FFT candidates, the net on the GPU, into scores.jsonl."""
    net = backbone._net()
    net.load_state_dict(torch.load(WEIGHTS))
    net.eval()
    done = (
        {json.loads(line)["key"] for line in open(f"{OUT}/scores.jsonl")}
        if os.path.exists(f"{OUT}/scores.jsonl")
        else set()
    )
    cells = {c["key"]: c for c in json.load(open(CELLS))}
    todo = [k for k in cells if k not in done and os.path.exists(_path(k)) and os.path.getsize(_path(k)) > 200]
    t0, n = time.time(), 0
    with open(f"{OUT}/scores.jsonl", "a") as log:  # one process, threaded FFTs: one copy of the 540 MB kernels
        for key, dets in map(_cands, todo):
            img = {key: np.asarray(Image.open(_path(key)).convert("L")).astype(np.float32) / 255}
            with torch.no_grad():
                for b in range(0, len(dets), 1024):
                    part = dets[b : b + 1024]
                    xs = [backbone._chip(img[key], d["x"], d["y"], d["r"]) for d in part]
                    for d, p in zip(
                        part, torch.sigmoid(net(backbone._batch(xs)).squeeze(1)).cpu().numpy(), strict=False
                    ):
                        d["p"] = float(p)
            sure = [d for d in dets if d["p"] >= PRE]
            backbone._predict(net, dets=sure, imgs=img)  # the frozen four-rotation mean, on the survivors only
            log.write(json.dumps({"key": key, "dets": _keep(cells[key], dets=sure)}) + "\n")
            log.flush()  # a killed chunk keeps what it scored
            n += 1
            if time.time() - t0 > BUDGET_S:
                break
    print(f"{'✅' if n == len(todo) else '⏳'} scored {n} of {len(todo)} left, {time.time() - t0:.0f} s")


def shortlist() -> None:
    """Score each cell by the kept detections within SITE_M; keep the TOP best sites at least APART_M apart."""
    cells = {c["key"]: c for c in json.load(open(CELLS))}
    rows = [cells[r["key"]] | {"dets": r["dets"]} for r in map(json.loads, open(f"{OUT}/scores.jsonl"))]
    xy = np.array([(c["lat"] * M_LAT, c["lon"] * m_lon(LAT0)) for c in rows])
    n = np.array([len(c["dets"]) for c in rows])
    for c, q in zip(rows, xy, strict=False):
        c["site"] = int(n[np.hypot(*(xy - q).T) <= SITE_M].sum())
    picked: list[dict] = []
    for c in sorted(rows, key=lambda c: (-c["site"], -len(c["dets"]))):
        if c["site"] and all(math.hypot((c["lat"] - q["lat"]) * M_LAT, (c["lon"] - q["lon"]) * m_lon(LAT0)) >= APART_M
                             for q in picked):  # fmt: skip
            picked.append(c)
        if len(picked) == TOP:
            break
    print(f"📋 {len(rows)} cells scored, {int((n > 0).sum())} with a detection, {int(n.sum())} in all;"
          f" {len(picked)} sites, best site scores {[c['site'] for c in picked[:10]]}")  # fmt: skip
    json.dump(picked, open(f"{OUT}/shortlist.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "fetch" and len(sys.argv) > 2:
        fetch(sys.argv[2])
        sys.exit()
    {
        "grid": grid,
        "fetch": fetch,
        "train": train,
        "score": score,
        "densify": densify,
        "grid_on": grid_on,
        "shortlist": shortlist,
    }[sys.argv[1]]()
