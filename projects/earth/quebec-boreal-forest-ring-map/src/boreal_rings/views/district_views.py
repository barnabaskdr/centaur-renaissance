"""Views for the in-district blind test (docs/cause.md, frozen 2026-12-07): the replica's rule, confined to the Abitibi
district box where the 298 rings lie, keeping AWAY_M from every place shown before (the replica's views included) and
APART_M from each other, in draw order. Usage: district_views.py N (from the run folder holding data/ and results/;
writes data/new-views-district.json)."""

import json
import math
import sys

import numpy as np
from shapely import STRtree, points
from shapely.geometry import shape

from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon
from boreal_rings.views import random_replica_views as replica

BOX = (49.4, 50.1, -79.5, -77.3)  # lat, lat, lon, lon: the district holding the 298 rings, east of the Ontario border
AWAY_M, APART_M = 2_500.0, 2_500.0  # one 2.5 km view's width from every earlier shown place and between views
SEED = 20261209
PREFIX = "udis"  # lidar_canopy_views.py renders names starting [dntufs]; no earlier view starts with udis
OUT = "data/new-views-district.json"


def shown() -> np.ndarray:
    """Return the replica's exclusion places, its own views included, with each clearance cut by its AWAY_M - AWAY_M."""
    replica.OUT = OUT  # the replica's shown() skips its own output file; skip ours and keep the replica's views instead
    near = np.array(replica.shown())
    near[:, 2] -= replica.AWAY_M - AWAY_M
    return near


def main() -> None:
    """Write the first N views the rule accepts, in draw order."""
    n = int(sys.argv[1])
    polys = [shape(f["geometry"]) for f in json.load(open("data/lidar-index.geojson"))["features"]]
    tree = STRtree(polys)
    near = shown()
    rng = np.random.default_rng(seed=SEED)
    s0, s1 = math.sin(math.radians(BOX[0])), math.sin(math.radians(BOX[1]))
    views: list[dict] = []
    drawn = 0
    while len(views) < n and drawn < 1_000_000:
        drawn += 1
        lat = math.degrees(math.asin(rng.uniform(s0, s1)))  # uniform in sin(lat): equal area
        lon = float(rng.uniform(BOX[2], BOX[3]))
        d = np.hypot((near[:, 0] - lat) * M_LAT, (near[:, 1] - lon) * m_lon(lat))
        if (d < near[:, 2]).any():
            continue
        if any(math.hypot((v["lat"] - lat) * M_LAT, (v["lon"] - lon) * m_lon(lat)) < APART_M for v in views):
            continue
        if not len(tree.query(points(lon, lat), predicate="intersects")):
            continue
        views.append({"view": f"{PREFIX}{len(views):03d}", "lat": round(lat, 5), "lon": round(lon, 5)})
    json.dump(views, open(OUT, "w"), indent=1)
    print(f"✅ {len(views)} views from {drawn} draws; {len(near)} exclusion places")


if __name__ == "__main__":
    main()
