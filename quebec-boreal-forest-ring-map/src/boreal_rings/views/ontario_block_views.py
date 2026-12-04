"""Label round five: 3x3 blocks of 2.5 km views around Open File 3708 Figure 5's Ontario dots, as frozen in probe.md.
`place OUT` writes the views; `fetch VIEWS` exports each from Ontario's 0.5 m lidar canopy-height model at 2.5 m, keeps
heights in data/lidar-o (value = metres x 8, 255 = no data) and renders annulus_cnn_census.py's input into data/lidar-h,
skipping views under half covered or with tiled strips; `colour VIEWS` draws the raw pane. Run from the probe folder.

"""

import csv
import io
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from httpx import Client
from PIL import Image, ImageFilter

BOX = (48.5, 50.0, -85.0, -80.0)  # lat, lat, lon, lon: Ontario's lidar box, as frozen
SEED, CAP, HALF_KM, CELL_KM, MAX_COVER = 20261122, 250, 1.25, 0.1, 0.25
LAT0, LON0 = 49.25, -82.5
N = 1000  # px per view side, annulus_cnn_census.py's N
NODATA = -9999.0  # imageSR is the native Web Mercator: a 4326 export at 2.5 m fails server-side
TILED = 0.08  # _tiled score: 3 of round five's 241 covered views scored 0.10-0.17, every other 0.05 or less
URL = "https://ws.geoservices.lrc.gov.on.ca/arcgis5/rest/services/Elevation/FRI_CHM_SPL/ImageServer/exportImage"


def _xy(lat: float, lon: float) -> tuple[float, float]:
    return (lon - LON0) * 111.2 * math.cos(math.radians(LAT0)), (lat - LAT0) * 111.2


def _latlon(x: float, *, y: float) -> tuple[float, float]:
    return round(LAT0 + y / 111.2, 5), round(LON0 + x / (111.2 * math.cos(math.radians(LAT0))), 5)


def place(out: str) -> None:
    """Write up to CAP views as view, lat, lon and source dot."""
    dots = [r for r in csv.DictReader(open("01-priors/fig5-dots.csv"))]
    dots = [r for r in dots if BOX[0] <= float(r["lat"]) <= BOX[1] and BOX[2] <= float(r["lon"]) <= BOX[3]]
    order = np.random.default_rng(SEED).permutation(len(dots))
    xs = np.arange(-260, 260, CELL_KM)
    ys = np.arange(-110, 110, CELL_KM)
    cover = np.zeros((len(ys), len(xs)), bool)
    rows: list[dict] = []
    for i in order:
        cx, cy = _xy(float(dots[i]["lat"]), float(dots[i]["lon"]))
        for dy in (-2.5, 0, 2.5):
            for dx in (-2.5, 0, 2.5):
                x, y = cx + dx, cy + dy
                box = (abs(ys - y) <= HALF_KM)[:, None] & (abs(xs - x) <= HALF_KM)[None, :]
                if len(rows) >= CAP or cover[box].mean() > MAX_COVER:
                    continue
                cover |= box
                lat, lon = _latlon(x, y=y)
                rows.append({"view": f"o{len(rows):03d}", "lat": lat, "lon": lon, "fig5_dot": dots[i]["dot"]})
    json.dump(rows, open(out, "w"), indent=1)
    print(f"✅ {len(dots)} Ontario dots; {len(rows)} views")


def _export(client: Client, *, v: dict) -> np.ndarray | None:
    dl, dx = HALF_KM / 111.2, HALF_KM / (111.2 * math.cos(math.radians(v["lat"])))
    params = {
        "bbox": f"{v['lon'] - dx},{v['lat'] - dl},{v['lon'] + dx},{v['lat'] + dl}",
        "bboxSR": 4326, "imageSR": 3857, "size": f"{N},{N}", "format": "tiff", "compression": "None",
        "pixelType": "F32", "noData": NODATA, "interpolation": "RSP_BilinearInterpolation", "f": "image",
    }  # fmt: skip
    r = client.get(URL, params=params)
    r.raise_for_status()
    try:
        return np.array(Image.open(io.BytesIO(r.content)), np.float32)
    except OSError:
        return None  # a tiny undecodable reply: empty ground, or a server failure on covered ground


# True when the layer holds a height at any of the view's centre and four quarter points.
def _probed(client: Client, *, v: dict) -> bool:
    dl, dx = HALF_KM / 222.4, HALF_KM / (222.4 * math.cos(math.radians(v["lat"])))
    for sy, sx in ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        g = json.dumps({"x": v["lon"] + sx * dx, "y": v["lat"] + sy * dl, "spatialReference": {"wkid": 4326}})
        params = {"geometry": g, "geometryType": "esriGeometryPoint", "returnGeometry": "false", "f": "json"}
        r = client.get(URL.replace("exportImage", "identify"), params=params)
        r.raise_for_status()
        if r.json().get("value", "NoData") != "NoData":
            return True
    return False


# The server now and then returns a shrunken copy tiled over a view (6 of 63) or an empty tile for covered ground
# (187 of 250, 2026-11-22), so a view is kept once two decoded exports agree, or as empty once identify finds no height.
def _agreed(client: Client, *, v: dict) -> np.ndarray:
    a = None
    for _ in range(6):
        b = _export(client=client, v=v)
        if b is None and not _probed(client=client, v=v):
            return np.full((N, N), NODATA, np.float32)
        if a is not None and b is not None:
            both = (a > NODATA / 2) & (b > NODATA / 2)
            far = (np.abs(a - b)[both] > 3).mean() if both.any() else 0.0  # metres
            if ((a > NODATA / 2) != (b > NODATA / 2)).mean() < 0.01 and far < 0.02:
                return b
        a = b if b is not None else a
        time.sleep(2)
    sys.exit(f"❌ {v['view']}: no two exports agree")


# Share of a view's pixels, 2 m canopy or taller, equal to within 1/8 m to the pixel 24-258 px away along the
# better axis: the server's stored mosaic repeats a shrunken copy in some strips, which every export then returns.
def _tiled(q: np.ndarray) -> float:
    q, tall = q.astype(np.int16), (q != 255) & (q >= 16)
    best = 0.0
    for s in range(24, 260, 2):
        for a, b, m in ((q[:-s], q[s:], tall[:-s] & tall[s:]), (q[:, :-s], q[:, s:], tall[:, :-s] & tall[:, s:])):
            best = max(best, float(((np.abs(a - b) <= 1) & m).sum() / q.size))
    return best


def _store(client: Client, *, v: dict) -> None:
    h = _agreed(client=client, v=v)
    if h.shape != (N, N):
        sys.exit(f"❌ {v['view']}: got {h.shape}")
    ok = h > NODATA / 2
    q = np.where(ok, np.clip(np.round(h * 8), 0, 254), 255).astype(np.uint8)
    Image.fromarray(q).save(f"data/lidar-o/{v['view']}.png")
    tiled = _tiled(q=q)
    if tiled >= TILED:
        print(f"⚠️ {v['view']} repeats tiles ({tiled:.2f}); left out", flush=True)
    elif ok.mean() >= 0.5:
        g = np.where(ok, np.clip(h, 0, 25), 0)
        g = Image.fromarray((g / 25 * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))
        a = np.asarray(g).astype(float)
        lo, hi = np.percentile(a, [2, 98])
        out = (np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(out).convert("RGB").save(f"data/lidar-h/{v['view']}.png")
    print(f"{v['view']} {ok.mean():.2f}", flush=True)


def fetch(views: str) -> None:
    """Export, store and render every view not yet fetched."""
    Path("data/lidar-o").mkdir(exist_ok=True)
    client = Client(timeout=300, headers={"User-Agent": "centaur-renaissance-research/0.1 (research probe)"})
    todo = [v for v in json.load(open(views)) if not Path(f"data/lidar-o/{v['view']}.png").exists()]
    with ThreadPoolExecutor(max_workers=4) as pool:  # one export takes about 8 s; serial, 250 views ran past an hour
        list(pool.map(lambda v: _store(client=client, v=v), todo))
    kept = sum(Path(f"data/lidar-h/{v['view']}.png").exists() for v in todo)
    print(f"✅ {kept} of {len(todo)} new views rendered for review")


def colour(views: str) -> None:
    """Render each covered view's heights on a ramp like Quebec's layer into data/lidar, for the review page."""
    ramp = np.array([[255, 255, 255], [150, 150, 150], [240, 150, 40], [230, 80, 170]], float)
    stops = np.array([0.0, 5.0, 15.0, 25.0])  # metres: white open, grey, orange, pink tall
    n = 0
    for v in json.load(open(views)):
        if not Path(f"data/lidar-h/{v['view']}.png").exists():
            continue
        q = np.asarray(Image.open(f"data/lidar-o/{v['view']}.png"))
        h = np.clip(q / 8, 0, 25)
        rgb = np.stack([np.interp(h, stops, ramp[:, c]) for c in range(3)], -1)
        rgb[q == 255] = 0
        Image.fromarray(rgb.astype(np.uint8)).save(f"data/lidar/{v['view']}.png")
        n += 1
    print(f"✅ {n} colour views")


if __name__ == "__main__":
    {"place": place, "fetch": fetch, "colour": colour}[sys.argv[1]](sys.argv[2])
