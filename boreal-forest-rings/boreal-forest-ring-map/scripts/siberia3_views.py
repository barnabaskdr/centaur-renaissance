"""Draw the Siberia arm's third 96 views, matched to the Quebec ring views on land cover (as siberia2_views.py) and on
terrain in the Copernicus 30 m DEM: overall relief, and the 100-300 m dome texture the rings sit on in Quebec's lidar.
`profile` adds the ring views' terrain percentiles to the WorldCover profile; `draw` keeps seeded centres inside both.
Usage: siberia3_views.py profile | draw OUT_JSON [REGION] (REGIONS key, default siberia; views PREFIX000…, shuffled)"""

import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import rasterio
import sat_views
import siberia2_views as s2
from PIL import Image
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter

N = 96
# Boxes (lat0, lat1, lon0, lon1) drawn by area, seed, view-name prefix. Karelia keeps east of 31.6° E, off Finland.
REGIONS = {
    "siberia": ([s2.BOX], 20261124, "t"),
    "karelia": ([(61.5, 66.5, 31.6, 36.5), (66.5, 68.5, 30.0, 40.0)], 20261127, "k"),  # Baltic shield: Karelia, Kola
    "estonia": ([(58.0, 59.45, 23.5, 27.3), (57.6, 58.0, 25.8, 27.3)], 20261203, "e"),  # spills a little into Latvia
    "finland": ([(63.0, 65.5, 23.0, 29.5)], 20261204, "g"),  # Ostrobothnia and Kainuu, west of the Russian border
    "sweden": ([(64.0, 67.0, 17.0, 23.0)], 20261205, "v"),  # Västerbotten and Norrbotten, east of the mountains
}
# Europe's managed forest almost never meets the Quebec match (0-1 in 40 sampled centres): only the view's own land
LOOSE = {"estonia", "finland", "sweden"}  # cover is matched there, with no 7.5 km built-up rule and no terrain bands.
PROFILE = Path("data/worldcover-dem-quebec-rings.json")
DEM = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"
DOME_PX = 5  # Gaussian sigma in 30 m rows: the residual keeps relief features of roughly 100-300 m, a ring's size
_open: dict[str, rasterio.DatasetReader] = {}


def terrain(lat: float, lon: float) -> dict[str, float]:
    """Return relief (5th-95th percentile range, m) and dome texture (std of DEM minus its blur, m) of a rated view."""
    la, lo = math.floor(lat), math.floor(lon)
    name = (
        f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
    )
    if name not in _open:
        _open[name] = rasterio.open(DEM.format(name))
    src = _open[name]
    dlat = s2.VIEW_M / 111_320
    dlon = dlat / math.cos(math.radians(lat))
    a = src.read(1, window=from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, src.transform)).astype(float)
    lo5, hi95 = np.percentile(a, [5, 95])
    return {"relief": round(float(hi95 - lo5), 2), "dome": round(float((a - gaussian_filter(a, DOME_PX)).std()), 3)}


def profile() -> None:
    """Write the WorldCover profile plus the 10th, 50th and 90th percentile of relief and dome over the ring views."""
    rows = [r for r in csv.DictReader(open("data/covariates.csv")) if int(r["rings"]) > 0]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        got = [terrain(lat=float(r["lat"]), lon=float(r["lon"])) for r in rows]
    out = json.loads(s2.PROFILE.read_text()) | {
        k: [round(float(np.percentile([g[k] for g in got], q)), 3) for q in (10, 50, 90)] for k in ("relief", "dome")
    }
    PROFILE.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("relief", "dome")}))


def _area(b: tuple[float, float, float, float]) -> float:
    return (b[3] - b[2]) * (math.sin(math.radians(b[1])) - math.sin(math.radians(b[0])))


def draw() -> None:
    """Write N land-cover- and terrain-matched sharp views to OUT_JSON and their images to data/sat/."""
    region = sys.argv[3] if len(sys.argv) > 3 else "siberia"
    boxes, seed, prefix = REGIONS[region]
    p = json.loads(PROFILE.read_text())
    floor = statistics.median(sat_views._sharpness(Image.open(f)) for f in Path("data/sat").glob("m*.png")) / 2
    rng, views, tried, matched = random.Random(seed), [], 0, 0
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        while len(views) < N:
            b = boxes[0] if len(boxes) == 1 else rng.choices(boxes, weights=[_area(x) for x in boxes])[0]
            lat, lon = round(rng.uniform(b[0], b[1]), 5), round(rng.uniform(b[2], b[3]), 5)
            tried += 1
            s, wide = s2.shares(lat=lat, lon=lon, half_m=s2.VIEW_M), s2.shares(lat=lat, lon=lon, half_m=s2.WIDE_M)
            if not s2._fits(s=s, wide=wide | {"built": 0} if region in LOOSE else wide, p=p):
                continue
            t = terrain(lat=lat, lon=lon)
            if region not in LOOSE and not all(p[k][0] <= t[k] <= p[k][2] for k in ("relief", "dome")):
                continue
            matched += 1
            img = sat_views.view(url=sat_views.URL, lat=lat, lon=lon)
            if sat_views._sharpness(img) >= floor:
                views.append({"lat": lat, "lon": lon, "worldcover": s, "terrain": t, "img": img})
            print(f"tried {tried}, matched {matched}, kept {len(views)}", flush=True)
    rng.shuffle(views)
    for i, v in enumerate(views):
        v["view"] = f"{prefix}{i:03d}"
        v.pop("img").save(f"data/sat/{v['view']}.png")
    json.dump(views, open(sys.argv[2], "w"), indent=1)
    print(f"✅ {len(views)} views from {tried} centres tried, {matched} matched → {sys.argv[2]}")


if __name__ == "__main__":
    {"profile": profile, "draw": draw}[sys.argv[1]]()
