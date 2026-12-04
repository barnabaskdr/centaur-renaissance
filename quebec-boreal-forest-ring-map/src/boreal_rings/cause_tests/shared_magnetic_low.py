"""Shared magnetic low over u000's and d037's ring-field lattices, frozen in probe.md: each view's local field level
(ring_rich_view_geology.py's contour-weighted level minus its 10 km surroundings) in views holding a ring against empty
ones.
Usage: python -m boreal_rings.cause_tests.shared_magnetic_low"""

import csv
import json
import math
import sqlite3

import numpy as np
from scipy.stats import mannwhitneyu

from boreal_rings.cause_tests import ring_rich_view_geology as rich

LATTICES = {
    "u000": ("data/new-views-field.json", "data/ring-confirm-field.csv"),
    "d037": ("data/new-views-patch2.json", "data/ring-confirm-patch2.csv"),
}


def main() -> None:
    """Print ring and empty views' field levels per lattice and pooled, with one-sided Mann–Whitney p-values."""
    db = sqlite3.connect(rich.Q / "Geophysique" / "GEOPH_SIGEOM_QC.gpkg")
    pooled: dict[bool, list[float]] = {True: [], False: []}
    for name, (views_path, labels_path) in LATTICES.items():
        ringed = {r["dot"] for r in csv.DictReader(open(labels_path)) if r["verdict"] == "ring"}
        groups: dict[bool, list[float]] = {True: [], False: []}
        for v in json.load(open(views_path)):
            length, level = rich._contours(db, lon=v["lon"], lat=v["lat"], half_km=1.25)
            _, around = rich._contours(db, lon=v["lon"], lat=v["lat"], half_km=5.0)
            value = level - around if length and not math.isnan(around) else 0.0
            groups[v["view"] in ringed].append(value)
            print(f"{name} {v['view']} {'ring' if v['view'] in ringed else 'none'} {value:.1f}")
        for k in groups:
            pooled[k] += groups[k]
        _report(name, g=groups)
    _report("pooled (decides)", g=pooled)


def _report(name: str, *, g: dict[bool, list[float]]) -> None:
    p = mannwhitneyu(g[True], g[False], alternative="less").pvalue
    print(
        f"{name}: ring views {len(g[True])} median {np.median(g[True]):.1f} nT, "
        f"empty {len(g[False])} median {np.median(g[False]):.1f} nT, one-sided p {p:.4f}"
    )


if __name__ == "__main__":
    main()
