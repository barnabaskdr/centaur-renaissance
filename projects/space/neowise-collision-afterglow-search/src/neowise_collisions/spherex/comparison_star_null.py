"""The comparison-star null of dust_temperature_fit.py, fixed in probe.md on 2026-11-14 before it is run: each
comparison star, measured against the others as the target is, gives the 4.2-5.0 um excess and temperature colour
mismatch alone yields.
Usage: comparison_star_null.py SPHEREX_TSV SOURCE_ID   (prints every star's excess and fit, then both calls)"""

import csv
import statistics as st
import sys

import numpy as np

from neowise_collisions.spherex.dust_temperature_fit import FIT, REF, WISE, _fit
from neowise_collisions.spherex.excess_check import BAND_B, _ratio

MIN_EX = 0.05  # a 4.2-5.0 um excess over the 2.0-3.0 um level below this gets no temperature
MIN_COOL = 2  # comparisons fitting under WISE's range before the cool fit counts as one mismatch gives


def _star(rows: list[dict], *, sid: str) -> tuple[float, float | None]:
    pts = _ratio(rows, target=sid)
    base = st.median(r for lam, r in pts if REF[0] <= lam < REF[1])
    ex = st.median(r / base - 1 for lam, r in pts if BAND_B[0] <= lam < BAND_B[1])
    if ex < MIN_EX:
        return ex, None
    use = [(lam, r / base - 1) for lam, r in pts if FIT[0] <= lam < FIT[1]]
    return ex, _fit(np.array([p[0] for p in use]), ex=np.array([p[1] for p in use]))


def main() -> None:
    """Print each star's excess and temperature, and call whether the candidate's stand out."""
    rows = [dict(r, lam=float(r["lam"]), flux=float(r["flux"]))
            for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")]  # fmt: skip
    sid = sys.argv[2]
    e0, t0 = _star(rows, sid=sid)
    print(f"candidate {sid}: excess {e0:+.3f}, T {t0 if t0 is None else round(t0)}")
    others = [r for r in rows if r["sid"] != sid]
    ids = sorted({str(r["sid"]) for r in others})
    comps = [_star(others, sid=c) for c in ids]
    for c, (e, t) in zip(ids, comps, strict=False):
        print(f"  comparison {c}: excess {e:+.3f}, T {t if t is None else round(t)}")
    top = max(e for e, _ in comps)
    cool = sum(t is not None and t < WISE[0] for _, t in comps)
    warm = sum(t is not None for _, t in comps)
    print(f"Excess: {'stands out' if e0 > top else 'within the comparisons'} (largest comparison {top:+.3f})")
    print(f"Temperature: {warm} comparisons with an excess, {cool} fit under {WISE[0]:.0f} K; "
          f"{'mismatch can give a cool fit' if cool >= MIN_COOL else 'mismatch gives no cool fit'}")  # fmt: skip


if __name__ == "__main__":
    main()
