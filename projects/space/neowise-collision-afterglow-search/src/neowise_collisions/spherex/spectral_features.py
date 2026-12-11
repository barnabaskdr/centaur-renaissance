"""Bin the SPHEREx spectrum of 6733428488637673984 against its field stars and test known features (exploratory).

Each star's flux over the median of the others in the same image, normalised to 2-3 um, as comparison_star_null.py does.
A feature is its window's median minus its sidebands', set against the comparisons'. Usage: spectral_features.py TSV SID
"""

import csv
import statistics as st
import sys

from neowise_collisions.spherex.dust_temperature_fit import REF
from neowise_collisions.spherex.excess_check import _ratio

BINS = [round(0.75 + 0.25 * i, 2) for i in range(18)]  # micron bin edges to 5.0
# (name, window, sidebands) in micron
FEATURES = (
    ("CO 2.29 bandhead", (2.28, 2.40), ((2.10, 2.27), (2.45, 2.60))),
    ("water ice 3.05", (2.95, 3.15), ((2.60, 2.85), (3.50, 3.70))),
    ("PAH 3.3", (3.25, 3.35), ((3.10, 3.20), (3.40, 3.50))),
    ("Br alpha 4.05", (4.02, 4.08), ((3.90, 3.99), (4.11, 4.20))),
    ("CO 4.6 fundamental", (4.55, 4.85), ((4.30, 4.50), (4.90, 5.00))),
)


def _norm(rows: list[dict], *, sid: str) -> list[tuple[float, float]]:
    pts = _ratio(rows, target=sid)
    base = st.median(r for lam, r in pts if REF[0] <= lam < REF[1])
    return [(lam, r / base) for lam, r in pts]


def _band(pts: list[tuple[float, float]], lo: float, hi: float) -> float | None:
    v = [r for lam, r in pts if lo <= lam < hi]
    return st.median(v) if len(v) >= 3 else None


def _feature(pts: list[tuple[float, float]], *, win: tuple, sides: tuple) -> float | None:
    w = _band(pts, *win)
    s = [x for x in (_band(pts, *b) for b in sides) if x is not None]
    return None if w is None or not s else w - st.mean(s)


def main() -> None:
    """Print the binned spectrum beside the comparisons' range, then each feature against the comparisons'."""
    rows = [dict(r, lam=float(r["lam"]), flux=float(r["flux"]))
            for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")]  # fmt: skip
    sid = sys.argv[2]
    target = _norm(rows, sid=sid)
    others = [r for r in rows if r["sid"] != sid]
    comps = [_norm(others, sid=c) for c in sorted({str(r["sid"]) for r in others})]
    print(f"{len(target)} target points, {len(comps)} comparisons; flux relative to the field, 2-3 um = 1")
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        t = _band(target, lo, hi)
        cs = [x for x in (_band(c, lo, hi) for c in comps) if x is not None]
        if t is not None and cs:
            print(
                f"  {lo:.2f}-{hi:.2f} um: {t:.3f} (comparisons {min(cs):.3f} to {max(cs):.3f}, median {st.median(cs):.3f})"
            )
    for name, win, sides in FEATURES:
        t = _feature(target, win=win, sides=sides)
        cs = sorted(x for x in (_feature(c, win=win, sides=sides) for c in comps) if x is not None)
        if t is None or not cs:
            print(f"{name}: too few points")
            continue
        rank = sum(c > t for c in cs) + 1
        print(
            f"{name}: {t:+.3f} (comparisons {cs[0]:+.3f} to {cs[-1]:+.3f}); rank {rank} of {len(cs) + 1} from the top"
        )


if __name__ == "__main__":
    main()
