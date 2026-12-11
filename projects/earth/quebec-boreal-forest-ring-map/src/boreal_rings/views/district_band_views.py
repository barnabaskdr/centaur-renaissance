"""Views for the in-district test's extension (docs/cause.md, amended 2026-12-07): the district rule on a 0.2° band
around the district box, east and north and south only (the Ontario border bounds the west), keeping AWAY_M from every
place the district rule avoided and from the district's own views. Usage: district_band_views.py N (from the run
folder; writes data/new-views-district-band.json)."""

import json
import math
import sys

import numpy as np
from shapely import STRtree, points
from shapely.geometry import shape

from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon
from boreal_rings.views import district_views as district

WIDEN = 0.2  # degrees added south, north and east of the district box
BOX = (district.BOX[0] - WIDEN, district.BOX[1] + WIDEN, district.BOX[2], district.BOX[3] + 2 * WIDEN)
SEED = 20261211
PREFIX = "tband"  # lidar_canopy_views.py renders names starting [dntufs]; no earlier view starts with tband
OUT = "data/new-views-district-band.json"


def main() -> None:
    """Write the first N band views the rule accepts, in draw order."""
    n = int(sys.argv[1])
    polys = [shape(f["geometry"]) for f in json.load(open("data/lidar-index.geojson"))["features"]]
    tree = STRtree(polys)
    shown = [[v["lat"], v["lon"], district.AWAY_M] for v in json.load(open(district.OUT))]
    near = np.vstack([district.shown(), shown])
    rng = np.random.default_rng(seed=SEED)
    s0, s1 = math.sin(math.radians(BOX[0])), math.sin(math.radians(BOX[1]))
    lat0, lat1, lon0, lon1 = district.BOX
    views: list[dict] = []
    drawn = 0
    while len(views) < n and drawn < 1_000_000:
        drawn += 1
        lat = math.degrees(math.asin(rng.uniform(s0, s1)))  # uniform in sin(lat): equal area
        lon = float(rng.uniform(BOX[2], BOX[3]))
        if lat0 <= lat <= lat1 and lon0 <= lon <= lon1:
            continue
        d = np.hypot((near[:, 0] - lat) * M_LAT, (near[:, 1] - lon) * m_lon(lat))
        if (d < near[:, 2]).any():
            continue
        if any(math.hypot((v["lat"] - lat) * M_LAT, (v["lon"] - lon) * m_lon(lat)) < district.APART_M for v in views):
            continue
        if not len(tree.query(points(lon, lat), predicate="intersects")):
            continue
        views.append({"view": f"{PREFIX}{len(views):03d}", "lat": round(lat, 5), "lon": round(lon, 5)})
    json.dump(views, open(OUT, "w"), indent=1)
    print(f"✅ {len(views)} views from {drawn} draws; {len(near)} exclusion places")


if __name__ == "__main__":
    main()
