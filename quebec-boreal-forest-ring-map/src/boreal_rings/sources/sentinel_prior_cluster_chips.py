"""Group Figure 4 priors into 1.5 km clusters and read a 5 km Sentinel-2 L2A chip (B08, TCI) around each one."""

import csv
import glob
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform
from rasterio.windows import from_bounds
from shapely.geometry import Point, shape

priors, out = sys.argv[1], sys.argv[2]
HALF = 2500
items = [f for p in sorted(glob.glob("data/stac-*.json")) for f in json.load(open(p))["features"]]
items.sort(key=lambda f: (f["properties"].get("s2:nodata_pixel_percentage", 0) > 5, f["properties"]["eo:cloud_cover"]))


def km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Return the distance in km between two (lat, lon) points."""
    return math.hypot((a[0] - b[0]) * 111.2, (a[1] - b[1]) * 111.2 * math.cos(math.radians(49.6)))


dots = list(csv.DictReader(open(priors)))
cent = []
for r in sorted(dots, key=lambda r: (float(r["lat"]), float(r["lon"]))):
    p = (float(r["lat"]), float(r["lon"]))
    if not any(km(p, c) < 1.5 for c in cent):
        cent.append(p)


def chip(i_c: tuple[int, tuple[float, float]]) -> dict:
    """Write one cluster's NIR and true-colour chips and return their metadata."""
    i, (lat, lon) = i_c
    name = f"c{i:03d}"
    for f in items:
        if not shape(f["geometry"]).buffer(-0.04).contains(Point(lon, lat)):
            continue
        res = {}
        for band in ("nir", "visual"):
            with rasterio.open(f["assets"][band]["href"]) as src:
                xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
                win = from_bounds(xs[0] - HALF, ys[0] - HALF, xs[0] + HALF, ys[0] + HALF, src.transform)
                res[band] = src.read(window=win, boundless=True, fill_value=0)
                crs, tr = str(src.crs), src.window_transform(win)
        if (res["visual"].sum(0) == 0).mean() > 0.02:
            continue
        nir = res["nir"][0].astype(float)
        lo, hi = np.percentile(nir, [2, 98])
        Image.fromarray((np.clip((nir - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(f"{out}/{name}_nir.png")
        Image.fromarray(np.moveaxis(res["visual"], 0, -1)).save(f"{out}/{name}_rgb.png")
        return {
            "chip": name,
            "lat": lat,
            "lon": lon,
            "item": f["id"],
            "cloud": f["properties"]["eo:cloud_cover"],
            "crs": crs,
            "transform": list(tr)[:6],
        }
    return {"chip": name, "lat": lat, "lon": lon, "item": None}


with ThreadPoolExecutor(8) as ex:
    log = list(ex.map(chip, enumerate(cent)))
json.dump(log, open(f"{out}/chips.json", "w"), indent=1)
print(f"✅ {sum(bool(r['item']) for r in log)} of {len(log)} chips")
