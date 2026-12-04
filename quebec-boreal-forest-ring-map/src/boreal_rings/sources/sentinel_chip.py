"""Read a 6x6 km Sentinel-2 L2A window (B04, B08, visual) around a point from Earth Search COGs and save PNG + npy."""

import json
import sys
import time

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform
from rasterio.windows import from_bounds

stac, item_id, lon, lat, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
f = next(x for x in json.load(open(stac))["features"] if x["id"] == item_id)
res = {}
t0 = time.time()
for band in ("red", "nir", "visual"):
    with rasterio.open(f["assets"][band]["href"]) as src:
        xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
        h = float(sys.argv[6]) if len(sys.argv) > 6 else 3000
        w = from_bounds(xs[0] - h, ys[0] - h, xs[0] + h, ys[0] + h, src.transform)
        res[band] = src.read(window=w)
print("read s", round(time.time() - t0, 1), {k: v.shape for k, v in res.items()})
np.save(out + "_nir.npy", res["nir"][0])
np.save(out + "_red.npy", res["red"][0])

Image.fromarray(np.moveaxis(res["visual"], 0, -1)).save(out + "_rgb.png")
nir = res["nir"][0].astype(float)
red = res["red"][0].astype(float)
ndvi = (nir - red) / np.maximum(nir + red, 1)
Image.fromarray((np.clip((ndvi - 0.2) / 0.7, 0, 1) * 255).astype(np.uint8)).save(out + "_ndvi.png")
print("ndvi pct 5/50/95", np.percentile(ndvi, [5, 50, 95]).round(3))
for b in ("nir", "red"):
    a = res[b][0].astype(float)
    lo, hi = np.percentile(a, [2, 98])
    Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(out + f"_{b}_str.png")
