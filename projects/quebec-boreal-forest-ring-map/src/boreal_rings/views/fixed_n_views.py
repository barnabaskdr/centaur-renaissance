"""Views for the fixed-N blind test (docs/cause.md, frozen 2026-12-09): the replica's rule over its Quebec box with a new
seed, keeping AWAY_M (half the replica's) from every place shown before (replica, district, band and dome-first sites included) and APART_M
from each other, in draw order up to the frozen view cap. Usage: fixed_n_views.py (from the run folder holding data/
and results/; writes data/new-views-fixed.json)."""

import csv
import json
import math

import numpy as np
from shapely import STRtree, points
from shapely.geometry import shape

from boreal_rings.dome_tests.dome_first_sites import OUT as DOME_FIRST_SITES
from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon
from boreal_rings.views import random_replica_views as replica

CAP = 2_700  # the view cap: 60 rings at the blind sets' lowest yield, 2.2 rings per 100 views
SEED = 20261217
PREFIX = "ufix"  # lidar_canopy_views.py renders names starting [dntufs]; no earlier view starts with ufix
OUT = "data/new-views-fixed.json"
AWAY_M = 5_000.0  # half the replica's clearance: at 10 km the box yields 448 views; 5 km still shares no ground with a 2.5 km view


def shown() -> np.ndarray:
    """Return the replica's exclusion places, its own views included, plus the dome-first sites at AWAY_M."""
    # replica.shown() skips the file named by its OUT; point it at ours so the replica's views stay excluded (frozen module)
    vars(replica)["OUT"] = OUT
    near = replica.shown()
    near += [(float(r["lat"]), float(r["lon"]), replica.AWAY_M) for r in csv.DictReader(open(DOME_FIRST_SITES))]
    out = np.array(near)
    out[:, 2] -= replica.AWAY_M - AWAY_M
    return out


def main() -> None:
    """Write the first CAP views the rule accepts, in draw order."""
    polys = [shape(f["geometry"]) for f in json.load(open("data/lidar-index.geojson"))["features"]]
    tree = STRtree(polys)
    near = shown()
    rng = np.random.default_rng(seed=SEED)
    box = replica.BOX
    s0, s1 = math.sin(math.radians(box[0])), math.sin(math.radians(box[1]))
    views: list[dict] = []
    drawn = 0
    while len(views) < CAP and drawn < 2_000_000:
        drawn += 1
        lat = math.degrees(math.asin(rng.uniform(s0, s1)))  # uniform in sin(lat): equal area
        lon = float(rng.uniform(box[2], box[3]))
        d = np.hypot((near[:, 0] - lat) * M_LAT, (near[:, 1] - lon) * m_lon(lat))
        if (d < near[:, 2]).any():
            continue
        if any(math.hypot((v["lat"] - lat) * M_LAT, (v["lon"] - lon) * m_lon(lat)) < replica.APART_M for v in views):
            continue
        if not len(tree.query(points(lon, lat), predicate="intersects")):
            continue
        views.append({"view": f"{PREFIX}{len(views):04d}", "lat": round(lat, 5), "lon": round(lon, 5)})
    json.dump(views, open(OUT, "w"), indent=1)
    print(f"✅ {len(views)} views from {drawn} draws; {len(near)} exclusion places")


if __name__ == "__main__":
    main()
