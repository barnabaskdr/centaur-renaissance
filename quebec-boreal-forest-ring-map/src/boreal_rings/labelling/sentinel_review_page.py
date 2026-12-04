"""One 2.5 km Sentinel-2 view (NIR | true colour, 2x) per Figure 4 dot and a local click-to-label review page.

A click records the ring centre in window pixels; the CSV carries lon/lat from each window's transform.
"""

import csv
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageOps
from rasterio.warp import transform
from rasterio.windows import from_bounds
from shapely.geometry import Point, shape

priors, out = sys.argv[1], sys.argv[2]
HALF = 1250
items = [f for p in sorted(glob.glob("data/stac-*.json")) for f in json.load(open(p))["features"]]
items.sort(key=lambda f: (f["properties"].get("s2:nodata_pixel_percentage", 0) > 5, f["properties"]["eo:cloud_cover"]))
dots = list(csv.DictReader(open(priors)))


def view(r: dict[str, str]) -> dict | None:
    """Write a dot's NIR and true-colour view and return its window metadata."""
    lon, lat = float(r["lon"]), float(r["lat"])
    for f in items:
        if not shape(f["geometry"]).buffer(-0.03).contains(Point(lon, lat)):
            continue
        res = {}
        for band in ("nir", "visual"):
            with rasterio.open(f["assets"][band]["href"]) as src:
                xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
                win = from_bounds(xs[0] - HALF, ys[0] - HALF, xs[0] + HALF, ys[0] + HALF, src.transform)
                res[band] = src.read(window=win, boundless=True, fill_value=0)
                crs, tr = str(src.crs), list(src.window_transform(win))[:6]
        if (res["visual"].sum(0) == 0).mean() > 0.02:
            continue
        nir = res["nir"][0].astype(float)
        lo, hi = np.percentile(nir, [2, 98])
        a = Image.fromarray((np.clip((nir - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).convert("RGB")
        b = ImageOps.autocontrast(Image.fromarray(np.moveaxis(res["visual"], 0, -1)), cutoff=1)
        n = a.size[0]
        im = Image.new("RGB", (4 * n + 8, 2 * n), "white")
        im.paste(a.resize((2 * n, 2 * n), Image.Resampling.LANCZOS), (0, 0))
        im.paste(b.resize((2 * n, 2 * n), Image.Resampling.LANCZOS), (2 * n + 8, 0))
        d = ImageDraw.Draw(im)
        for ox in (0, 2 * n + 8):
            d.ellipse([ox + n - 6, n - 6, ox + n + 6, n + 6], outline=(255, 0, 255), width=2)
        im.save(f"{out}/{r['dot']}.jpg", quality=85)
        return {
            "dot": r["dot"],
            "lon": lon,
            "lat": lat,
            "r_px_fig": float(r["r_px"]),
            "item": f["id"],
            "crs": crs,
            "transform": tr,
            "n": n,
        }
    return None


with ThreadPoolExecutor(8) as ex:
    views = [v for v in ex.map(view, dots) if v]
json.dump(views, open(f"{out}/views.json", "w"), indent=1)
print(f"✅ {len(views)} of {len(dots)} views")
