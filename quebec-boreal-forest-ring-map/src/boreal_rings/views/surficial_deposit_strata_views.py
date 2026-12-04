"""New 2.5 km lidar views stratified by SIGÉOM surficial deposit, blind to rings: centres on a 0.5 km lattice within
NEAR_KM of a Figure 4 dot, each view at most a quarter covered by any earlier view, drawn in seeded random order per
deposit group (organic, till, glaciolacustrine) without overlapping each other, PER_GROUP each.
Usage: surficial_deposit_strata_views.py OUT PREFIX PER_GROUP LAYER FIELD"""

import csv
import json
import math
import sqlite3
import sys

import numpy as np

from boreal_rings.cause_tests.view_covariates import Q, _deposit

HALF_KM, STEP_KM, CELL_KM, MAX_COVER, NEAR_KM, SEED = 1.25, 0.5, 0.1, 0.25, 5.0, 20261121
LAT0 = 49.65  # projection centre of Figure 4's frame, as in ring_rich_lattice_views.py
GROUPS = ("organic", "till", "glaciolacustrine")
EARLIER = ("data/new-views.json", "data/new-views-r3.json", "data/new-views-r3b.json", "data/new-views-field.json")


def _xy(lat: float, lon: float) -> tuple[float, float]:
    return (lon + 78.5) * 111.2 * math.cos(math.radians(LAT0)), (lat - LAT0) * 111.2


def _latlon(x: float, *, y: float) -> tuple[float, float]:
    return round(LAT0 + y / 111.2, 5), round(x / (111.2 * math.cos(math.radians(LAT0))) - 78.5, 5)


def main() -> None:
    """Write PER_GROUP views per deposit group as view, lat, lon, deposit and km to the nearest dot."""
    out, prefix, per = sys.argv[1], sys.argv[2], int(sys.argv[3])
    dots = np.array([_xy(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open("data/priors.csv"))])
    seen = [tuple(d) for d in dots]
    for f in EARLIER:
        seen += [_xy(v["lat"], v["lon"]) for v in json.load(open(f))]
    views = np.array(seen)
    xs = np.arange(views[:, 0].min() - 6, views[:, 0].max() + 6, CELL_KM)
    ys = np.arange(views[:, 1].min() - 6, views[:, 1].max() + 6, CELL_KM)
    cover = np.zeros((len(ys), len(xs)), bool)
    for x, y in views:
        cover[(abs(ys - y) <= HALF_KM)[:, None] & (abs(xs - x) <= HALF_KM)[None, :]] = True
    cands = []
    for y in np.arange(ys[0] + HALF_KM, ys[-1] - HALF_KM, STEP_KM):
        for x in np.arange(xs[0] + HALF_KM, xs[-1] - HALF_KM, STEP_KM):
            box = (abs(ys - y) <= HALF_KM)[:, None] & (abs(xs - x) <= HALF_KM)[None, :]
            km = float(np.hypot(*(dots - [x, y]).T).min())
            if km <= NEAR_KM and cover[box].mean() <= MAX_COVER:
                cands.append((float(x), float(y), km))
    db = sqlite3.connect(next(Q.glob("*.gpkg")))
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(cands))
    picked: dict[str, list[tuple[float, float, float]]] = {g: [] for g in GROUPS}
    counts = dict.fromkeys(GROUPS, 0)
    for i in order:
        x, y, km = cands[i]
        lat, lon = _latlon(x, y=y)
        dep = _deposit(lon, lat=lat, db=db, layer=sys.argv[4], field=sys.argv[5])
        if dep not in picked:
            continue
        counts[dep] += 1
        taken = [p for g in picked.values() for p in g]
        if len(picked[dep]) < per and all(max(abs(x - p[0]), abs(y - p[1])) >= 2 * HALF_KM for p in taken):
            picked[dep].append((x, y, km))
    rows = []
    for g in GROUPS:
        for x, y, km in picked[g]:
            lat, lon = _latlon(x, y=y)
            rows.append(
                {"view": f"{prefix}{len(rows):03d}", "lat": lat, "lon": lon, "deposit": g, "dot_km": round(km, 2)}
            )
    json.dump(rows, open(out, "w"), indent=1)
    print(f"✅ {len(cands)} lattice cells; seen per group {counts}; picked {[len(picked[g]) for g in GROUPS]}")


if __name__ == "__main__":
    main()
