"""New 2.5 km lidar views beside ground already rich in labelled rings: centres on a 0.5 km lattice whose view is at
most a quarter covered by any earlier view, holding a labelled ring within 3 km, densest first and not overlapping
each other. Usage: ring_rich_lattice_views.py OUT PREFIX"""

import csv
import json
import math
import sys

import numpy as np

HALF_KM, STEP_KM, CELL_KM, MAX_COVER, NEAR_KM = 1.25, 0.5, 0.1, 0.25, 3.0
LAT0 = 49.65  # projection centre of Figure 4's frame


def _xy(lat: float, lon: float) -> tuple[float, float]:
    return (lon + 78.5) * 111.2 * math.cos(math.radians(LAT0)), (lat - LAT0) * 111.2


def main() -> None:
    """Write the qualifying views as view, lat, lon and the labelled rings within NEAR_KM."""
    out, prefix = sys.argv[1], sys.argv[2]
    seen = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open("data/priors.csv"))]
    for f in ("data/new-views.json", "data/new-views-r3.json"):
        seen += [(v["lat"], v["lon"]) for v in json.load(open(f))]
    views = np.array([_xy(*v) for v in seen])
    rings = np.array([_xy(r["lat"], r["lon"]) for r in json.load(open("data/ring-labels.json"))])
    xs = np.arange(views[:, 0].min() - 5, views[:, 0].max() + 5, CELL_KM)
    ys = np.arange(views[:, 1].min() - 5, views[:, 1].max() + 5, CELL_KM)
    cover = np.zeros((len(ys), len(xs)), bool)
    for x, y in views:
        cover[(abs(ys - y) <= HALF_KM)[:, None] & (abs(xs - x) <= HALF_KM)[None, :]] = True
    cands = []
    for y in np.arange(ys[0] + HALF_KM, ys[-1] - HALF_KM, STEP_KM):
        for x in np.arange(xs[0] + HALF_KM, xs[-1] - HALF_KM, STEP_KM):
            box = (abs(ys - y) <= HALF_KM)[:, None] & (abs(xs - x) <= HALF_KM)[None, :]
            near = int((np.hypot(*(rings - [x, y]).T) <= NEAR_KM).sum())
            if cover[box].mean() <= MAX_COVER and near:
                cands.append((near, float(x), float(y)))
    cands.sort(key=lambda c: -c[0])
    picked: list[tuple[int, float, float]] = []
    for c in cands:
        if all(max(abs(c[1] - p[1]), abs(c[2] - p[2])) >= 2 * HALF_KM for p in picked):
            picked.append(c)
    kx = 111.2 * math.cos(math.radians(LAT0))
    rows = [
        {"view": f"{prefix}{i:03d}", "lat": round(LAT0 + y / 111.2, 5), "lon": round(x / kx - 78.5, 5), "near_rings": n}
        for i, (n, x, y) in enumerate(picked)
    ]
    json.dump(rows, open(out, "w"), indent=1)
    print(f"✅ {len(rows)} views, {sum(p[0] for p in picked)} labelled rings within {NEAR_KM} km in all")


if __name__ == "__main__":
    main()
