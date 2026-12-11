"""Draw the Siberia arm's second 96 views, matched to the Quebec ring views' land cover in ESA WorldCover 2021 (10 m):
`profile` reads the class shares of every Quebec view with a ring; `draw` keeps seeded centres north of 60° N whose
shares fall inside that profile, with no built-up pixel nearby, and Esri imagery sharp enough to rate.
Usage: siberia_landcover_matched_views.py profile | draw OUT_JSON (views s000…, shuffled)"""

import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import from_bounds

from boreal_rings.sources import esri_imagery_views as sat_views

SEED, N = 20261126, 96
BOX = (60.0, 64.0, 64.0, 90.0)  # West Siberian Plain taiga north of 60° N (ArcticDEM cover), to the Yenisei
VIEW_M, WIDE_M = 1250, 3750  # half-widths: the rated 2.5 km view; a 7.5 km square that must hold no built-up pixel
CLASSES = {"tree": 10, "shrub": 20, "grass": 30, "crop": 40, "built": 50, "bare": 60, "water": 80, "wetland": 90}
PROFILE = Path("data/worldcover-quebec-rings.json")
TILE = "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"
_open: dict[str, rasterio.DatasetReader] = {}


def _tile(lat: float, lon: float) -> rasterio.DatasetReader:
    la, lo = math.floor(lat / 3) * 3, math.floor(lon / 3) * 3
    name = f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
    if name not in _open:
        _open[name] = rasterio.open(TILE.format(name))
    return _open[name]


def shares(lat: float, *, lon: float, half_m: float) -> dict[str, float]:
    """Return each WorldCover class's share of the square of half-width HALF_M around a point (within one tile)."""
    dlat = half_m / 111_320
    dlon = dlat / math.cos(math.radians(lat))
    src = _tile(lat=lat, lon=lon)
    a = src.read(1, window=from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, src.transform))
    return {k: round(float((a == v).mean()), 4) for k, v in CLASSES.items()}


def profile() -> None:
    """Write the 10th and 90th percentile of each class share over the Quebec views with at least one ring."""
    rows = [r for r in csv.DictReader(open("data/covariates.csv")) if int(r["rings"]) > 0]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        got = [shares(lat=float(r["lat"]), lon=float(r["lon"]), half_m=VIEW_M) for r in rows]
        wide = [shares(lat=float(r["lat"]), lon=float(r["lon"]), half_m=WIDE_M) for r in rows]
    out = {k: [round(float(np.percentile([g[k] for g in got], q)), 4) for q in (10, 50, 90)] for k in CLASSES} | {
        "views": len(rows),
        "wide_water_any": sum(w["water"] > 0 for w in wide) / len(rows),
    }
    PROFILE.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def _fits(s: dict[str, float], *, wide: dict[str, float], p: dict) -> bool:
    # Tree at least the ring views' 10th percentile, wetland and water at most their 90th, nothing built in 7.5 km,
    off = s["crop"] + s["bare"] + s["built"]  # and water within 7.5 km, as 99% of Quebec ring views have.
    return (
        s["tree"] >= p["tree"][0]
        and s["wetland"] <= p["wetland"][2]
        and s["water"] <= p["water"][2]
        and (off <= p["crop"][2] + p["bare"][2] + p["built"][2] and wide["built"] == 0 and wide["water"] > 0)
    )


def draw() -> None:
    """Write N matched, sharp views to OUT_JSON and their images to data/sat/, logging how many centres were tried."""
    p = json.loads(PROFILE.read_text())
    floor = statistics.median(sat_views._sharpness(Image.open(f)) for f in Path("data/sat").glob("m*.png")) / 2
    rng, views, tried, matched = random.Random(SEED), [], 0, 0
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        while len(views) < N:
            lat, lon = round(rng.uniform(BOX[0], BOX[1]), 5), round(rng.uniform(BOX[2], BOX[3]), 5)
            tried += 1
            s, wide = shares(lat=lat, lon=lon, half_m=VIEW_M), shares(lat=lat, lon=lon, half_m=WIDE_M)
            if not _fits(s=s, wide=wide, p=p):
                continue
            matched += 1
            img = sat_views.view(url=sat_views.URL, lat=lat, lon=lon)
            if sat_views._sharpness(img) >= floor:
                views.append({"lat": lat, "lon": lon, "worldcover": s, "img": img})
    rng.shuffle(views)
    for i, v in enumerate(views):
        v["view"] = f"s{i:03d}"
        v.pop("img").save(f"data/sat/{v['view']}.png")
    json.dump(views, open(sys.argv[2], "w"), indent=1)
    print(f"✅ {len(views)} views from {tried} centres tried, {matched} matched → {sys.argv[2]}")


if __name__ == "__main__":
    {"profile": profile, "draw": draw}[sys.argv[1]]()
