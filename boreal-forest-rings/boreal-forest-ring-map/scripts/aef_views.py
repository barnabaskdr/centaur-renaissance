"""Cut AlphaEarth's 2024 annual embedding to each ring view's 2.5 km square at 10 m, for eo_probe.py's AlphaEarth arm.
Runs in h1's science lane (the 64-band 1024 px blocks are about 50 GB for the 464 views); writes OUT/v/<view>.npy as
the raw int8 values (-128 masked) warped by nearest neighbour, then packs them into OUT/aef_grids.npz.
Usage: aef_views.py VIEWS TILES OUT  (VIEWS: h1/views.json; TILES: h1/aef_tiles.csv, Source Cooperative's index cut)."""

import csv
import functools
import json
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio import windows
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds

AEF_N = 250  # a view's 2.5 km at AlphaEarth's 10 m
BASE = "/vsicurl/https://data.source.coop/tge-labs/aef/"
os.environ |= {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}  # GDAL otherwise lists the bucket on every open


def _view(v: dict, tiles: list[dict]) -> np.ndarray:
    w, s, e, n = v["w"], v["s"], v["e"], v["n"]
    out = np.full((64, AEF_N, AEF_N), -128, np.int8)
    for t in tiles:
        if t["wgs84_west"] > e or t["wgs84_east"] < w or t["wgs84_south"] > n or t["wgs84_north"] < s:
            continue
        src = _open(t["path"].split("/tge-labs/aef/")[1])  # the index names s3:// object URIs
        # the COGs are stored bottom-up (positive y resolution), so the window comes from the inverse affine
        x0, y0, x1, y1 = transform_bounds("EPSG:4326", src.crs, w, s, e, n)
        cols, rows = zip(*(~src.transform * (x, y) for x in (x0, x1) for y in (y0, y1)))
        c0, r0 = max(0, int(min(cols)) - 1), max(0, int(min(rows)) - 1)
        c1, r1 = min(src.width, int(max(cols)) + 2), min(src.height, int(max(rows)) + 2)
        if c1 <= c0 or r1 <= r0:
            continue
        win = ((r0, r1), (c0, c1))  # rasterio's (rows, cols) pair; ty cannot see Window's attrs constructor
        part = np.full_like(out, -128)
        reproject(
            source=src.read(window=win),
            destination=part,
            src_transform=windows.transform(win, src.transform),
            src_crs=src.crs,
            src_nodata=-128,
            dst_transform=from_bounds(w, s, e, n, AEF_N, AEF_N),
            dst_crs="EPSG:4326",
            dst_nodata=-128,
            resampling=Resampling.nearest,
        )
        fill = (out[0] == -128) & (part[0] != -128)
        out[:, fill] = part[:, fill]
    return out


@functools.cache
def _open(key: str) -> rasterio.DatasetReader:
    return rasterio.open(BASE + key)


def main(views_path: str, tiles_path: str, out_dir: str) -> None:
    """Write every view's square that is not yet on disk, then pack all of them."""
    views = json.load(open(views_path))
    tiles = [
        {"path": r["path"], **{k: float(r[k]) for k in r if k != "path"}} for r in csv.DictReader(open(tiles_path))
    ]
    loose = Path(out_dir) / "v"
    loose.mkdir(parents=True, exist_ok=True)
    todo = [v for v in views if not (loose / f"{v['dot']}.npy").exists()]

    for k, v in enumerate(sorted(todo, key=lambda v: (round(v["w"] / 0.14), round(v["s"] / 0.09)))):
        tmp = loose / f"{v['dot']}.tmp.npy"
        np.save(tmp, _view(v, tiles))
        tmp.replace(loose / f"{v['dot']}.npy")
        print(f"{k + 1}/{len(todo)} views", flush=True)
    np.savez(Path(out_dir) / "aef_grids.npz", **{v["dot"]: np.load(loose / f"{v['dot']}.npy") for v in views})
    print("packed", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4]) if len(sys.argv) == 4 else sys.exit(__doc__)
