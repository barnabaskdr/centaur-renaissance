"""Views for the fresh Quebec replica (docs/cause.md, frozen 2026-12-07): seeded, area-uniform points on Quebec's lidar
in BOX, each AWAY_M from every place an earlier page showed or a source mapped, and APART_M from each other, in draw
order so a prefix of the list is itself the rule's sample. Usage: random_replica_views.py N (from the run folder holding
data/ and results/; writes data/new-views-replica.json)."""

import csv
import glob
import json
import math
import sys

import numpy as np
from shapely import STRtree, points
from shapely.geometry import shape

from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon, rings

BOX = (48.0, 52.0, -79.52, -75.0)  # lat, lat, lon, lon: Quebec's lidar south of 52 N, east of the Ontario border
AWAY_M, APART_M = 10_000.0, 2_500.0  # from every earlier shown place; between replica views (one 2.5 km view each)
SEED = 20261208
PREFIX = "urep"  # lidar_canopy_views.py renders names starting [dntufs]; no earlier view starts with urep
OUT: str = "data/new-views-replica.json"  # district_views.py repoints it
# ring_marking_pages.py's cluster and control tiles; importing it would load the sweep's trained-model threshold
CLUSTER_SITES, CLUSTER_M = ("s000", "s001", "s004", "s005", "s023"), 10_000
N_CONTROLS, CONTROL_SEED, CONTROL_FAR_M = 50, 20261130, 30_000


def _coords(x: object, *, acc: list[tuple[float, float]]) -> None:
    if isinstance(x, dict):
        if isinstance(x.get("lat"), int | float) and isinstance(x.get("lon"), int | float):
            acc.append((float(x["lat"]), float(x["lon"])))
        for v in x.values():
            _coords(v, acc=acc)
    elif isinstance(x, list):
        for v in x:
            _coords(v, acc=acc)


def _controls(sites: list[dict]) -> list[tuple[float, float]]:
    # ring_marking_pages.clusters' blind control tiles, redrawn by its seed without fetching their chips
    avoid = [(r["lat"], r["lon"]) for r in rings()]
    for path in ("data/airphoto/marks-small-2026-11-29.csv", "data/airphoto/marks-hunt-2026-11-29.csv"):
        avoid += [(float(m["lat"]), float(m["lon"])) for m in csv.DictReader(open(path))]
    avoid += [(float(m["lat"]), float(m["lon"])) for m in csv.DictReader(open("data/airphoto/marks-sweep-2026-11-29.csv"))
              if m["lat"]]  # fmt: skip
    avoid += [(s["lat"], s["lon"]) for s in sites]
    lats = [sites[int(k[1:])]["lat"] for k in CLUSTER_SITES]
    scored = {}
    for line in open("results/sweep-lidar/scores.jsonl"):
        r = json.loads(line)
        scored[r["key"]] = r["dets"]
    av = np.array(avoid)
    pool = []
    for c in json.load(open("results/sweep-lidar/cells.json")):
        if c.get("src", "qc") != "qc" or scored.get(c["key"]) != [] or not min(lats) - 1 <= c["lat"] <= max(lats) + 1:
            continue
        d = np.hypot((av[:, 0] - c["lat"]) * M_LAT, (av[:, 1] - c["lon"]) * m_lon(c["lat"]))
        if d.min() > CONTROL_FAR_M:
            pool.append((c["lat"], c["lon"]))
    picks = np.random.default_rng(seed=CONTROL_SEED).choice(len(pool), size=N_CONTROLS, replace=False)
    return [pool[i] for i in picks]


def shown() -> list[tuple[float, float, float]]:
    """Return every earlier shown or mapped place as lat, lon and the clearance a replica view keeps from it in m."""
    acc: list[tuple[float, float]] = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open("data/priors.csv"))]
    files = glob.glob("data/new-views*.json") + glob.glob("data/ring-labels*.json") + ["results/crossing-pairs.json"]
    files += ["results/sweep-lidar/shortlist-all.json", "results/sweep-lidar/shortlist.json"]
    for f in files:
        if not f.endswith(OUT):
            _coords(json.load(open(f)), acc=acc)
    acc += [(r["lat"], r["lon"]) for r in rings()]
    tables = glob.glob("data/airphoto/*.csv") + glob.glob("data/ring-confirm-*.csv") + ["results/published-sets.csv"]
    for f in tables:
        acc += [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open(f)) if r.get("lat") and r.get("lon")]
    sites = json.load(open("results/sweep-lidar/shortlist.json"))
    acc += _controls(sites)
    out = [(a, b, AWAY_M) for a, b in acc]
    # the ring-clusters page tiled every cell within CLUSTER_M of these sites
    out += [(sites[int(k[1:])]["lat"], sites[int(k[1:])]["lon"], CLUSTER_M + AWAY_M) for k in CLUSTER_SITES]
    return out


def main() -> None:
    """Write the first N views the rule accepts, in draw order."""
    n = int(sys.argv[1])
    polys = [shape(f["geometry"]) for f in json.load(open("data/lidar-index.geojson"))["features"]]
    tree = STRtree(polys)
    near = np.array(shown())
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
