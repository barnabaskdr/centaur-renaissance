"""The SPHEREx trend check fixed in probe.md on 2026-11-14 before it is run: does a star's 4.2-5.0 um excess, measured
by excess_check.py's own ratio within each survey pass, change from the first pass to the last?
Usage: excess_trend.py SPHEREX_TSV SOURCE_ID   (prints each pass's excess and the call)"""

import csv
import math
import sys

from neowise_collisions.spherex.excess_check import BAND_B, _excess, _ratio

GAP_D = 60.0  # days without an image that separate two passes
SIG, MIN_CHANGE = 3.0, 0.05


def main() -> None:
    """Print the excess per SPHEREx pass and call the first-to-last change."""
    rows = [dict(r, lam=float(r["lam"]), flux=float(r["flux"]), mjd=float(r["mjd"]))
            for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")]  # fmt: skip
    sid = sys.argv[2]
    days = sorted({float(r["mjd"]) for r in rows})
    edges = [days[0]] + [b for a, b in zip(days, days[1:], strict=False) if b - a > GAP_D]
    passes = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else math.inf
        e, s, n = _excess(_ratio([r for r in rows if lo <= float(r["mjd"]) < hi], target=sid), band=BAND_B)
        passes.append((e, s))
        print(f"Pass from MJD {lo:.0f}: {BAND_B[0]}-{BAND_B[1]} um excess {e:+.3f} ± {s:.3f} ({n} images)")
    (e0, s0), (e1, s1) = passes[0], passes[-1]
    d, sd = e1 - e0, math.hypot(s0, s1)
    call = ("fading" if d <= -MIN_CHANGE and d <= -SIG * sd else "rising" if d >= MIN_CHANGE and d >= SIG * sd
            else "steady" if abs(d) + SIG * sd < MIN_CHANGE else "undecided")  # fmt: skip
    print(f"First to last pass: {d:+.3f} ± {sd:.3f}; {call}")


if __name__ == "__main__":
    main()
