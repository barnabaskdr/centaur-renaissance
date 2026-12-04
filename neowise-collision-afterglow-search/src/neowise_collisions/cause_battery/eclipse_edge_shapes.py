"""Run the frozen T9 edge-shape test (probe.md "Cause battery"): ingress and egress durations per ASAS-SN V3 camera.

Each edge is a logistic in flux between the camera's level and its floor; its 90%–10% (or 10%–90%) duration is 2 ln 9
times the logistic width. Egress over ingress beyond 2 or under 0.5 is ASYMMETRIC. Usage: eclipse_edge_shapes.py CSV"""

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

JD_MJD = 2400000.5
MID = 57880.0  # mid-eclipse, between Gaia's in-eclipse transits
INGRESS, EGRESS = (57700.0, MID), (MID, 58060.0)
WIDTH = 2 * math.log(9)
MIN_EDGE_POINTS = 2  # points between 10% and 90% of the step, so the width is measured, not bounded


def _logistic(t: np.ndarray, level: float, floor: float, t0: float, w: float) -> np.ndarray:
    return floor + (level - floor) / (1 + np.exp((t - t0) / w))


def _fit(t: np.ndarray, *, f: np.ndarray, e: np.ndarray, falling: bool) -> tuple[float, float, int] | None:
    sign = 1 if falling else -1
    level, floor = np.median(f[: max(3, len(f) // 5)] if falling else f[-max(3, len(f) // 5) :]), 0.0
    p0 = [level, floor, t[np.argmin(np.abs(f - level / 2))], sign * 3.0]
    try:
        p, cov = curve_fit(_logistic, t, f, p0=p0, sigma=e, absolute_sigma=False, maxfev=20000)
    except RuntimeError:
        return None
    frac = (_logistic(t, *p) - p[1]) / (p[0] - p[1])
    inside = int(((frac > 0.1) & (frac < 0.9)).sum())
    return WIDTH * abs(p[3]), WIDTH * math.sqrt(cov[3, 3]), inside


def main() -> None:
    """Print each camera's ingress and egress durations and their ratio's call."""
    lines = [x for x in Path(sys.argv[1]).read_text().splitlines() if not x.startswith("#")]
    rows = list(csv.DictReader(lines))
    print("T9 edge shape (logistic fits, 90%–10% durations in days)")
    for cam in sorted({(r["band"], r["camera"]) for r in rows}):
        c = sorted((float(r["bjd"]) - JD_MJD, float(r["flux"]), float(r["flux_err"]))
                   for r in rows if (r["band"], r["camera"]) == cam)  # fmt: skip
        edges = {}
        for name, (lo, hi), falling in (("ingress", INGRESS, True), ("egress", EGRESS, False)):
            a = np.array([p for p in c if lo < p[0] < hi])
            edges[name] = (
                _fit(a[:, 0], f=a[:, 1], e=np.maximum(a[:, 2], 1e-3), falling=falling) if len(a) >= 8 else None
            )
        ing, egr = edges["ingress"], edges["egress"]
        if ing is None or egr is None:
            print(f"  {cam[0]} {cam[1]}: an edge has under 8 points or no fit; skipped")
            continue
        (di, ei, ni), (de, ee, ne) = ing, egr
        if min(ni, ne) < MIN_EDGE_POINTS:
            print(f"  {cam[0]} {cam[1]}: ingress {di:.1f} d ({ni} on edge), egress {de:.1f} d ({ne} on edge); "
                  f"under {MIN_EDGE_POINTS} points on an edge, no call")  # fmt: skip
            continue
        ratio = de / di
        err = ratio * math.hypot(ee / de, ei / di)
        call = "ASYMMETRIC" if ratio > 2 or ratio < 0.5 else "symmetric"
        print(f"  {cam[0]} {cam[1]}: ingress {di:.1f} ± {ei:.1f} d ({ni} on edge), egress {de:.1f} ± {ee:.1f} d "
              f"({ne} on edge); egress/ingress {ratio:.2f} ± {err:.2f} → {call}")  # fmt: skip


if __name__ == "__main__":
    main()
