"""The SPHEREx dust-temperature fit fixed in probe.md on 2026-11-14 before it is run: fit one blackbody, over a 6,000 K
photosphere, to a star's fractional excess at 3.0-5.0 um and compare its temperature with the WISE two-band fit.
Usage: dust_temperature_fit.py SPHEREX_TSV SOURCE_ID   (prints the fit, its bootstrap spread and the call)"""

import csv
import statistics as st
import sys

import numpy as np

from neowise_collisions.spherex.excess_check import _ratio
from neowise_collisions.vetting.dust_temperature import DRAWS, HC_K, SEED

PHOT_K = 6000.0  # the star's Gaia Teff, rounded
REF, FIT = (2.0, 3.0), (3.0, 5.0)  # micron: the baseline the excess is measured from, and the fitted span
T_GRID = np.linspace(150.0, 3000.0, 2851)
WISE = (576.0, 667.0)  # the unTimely fit's 16-84% range


# Blackbody excess over the photosphere per unit amplitude: one row per grid temperature, one column per wavelength.
def _shape(lam: np.ndarray) -> np.ndarray:
    return np.expm1(HC_K / (lam * PHOT_K))[None, :] / np.expm1(HC_K / (lam[None, :] * T_GRID[:, None]))


def _fit(lam: np.ndarray, *, ex: np.ndarray) -> float:
    m = _shape(lam)
    amp = (m @ ex) / (m * m).sum(axis=1)
    return float(T_GRID[np.argmin(((ex[None, :] - amp[:, None] * m) ** 2).sum(axis=1))])


def main() -> None:
    """Fit the excess temperature, bootstrap it over images and print the call."""
    rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
    rows = [dict(r, lam=float(r["lam"]), flux=float(r["flux"])) for r in rows]
    pts = _ratio(rows, target=sys.argv[2])
    base = st.median(r for lam, r in pts if REF[0] <= lam < REF[1])
    use = [(lam, r / base - 1) for lam, r in pts if FIT[0] <= lam < FIT[1]]
    lam, ex = np.array([p[0] for p in use]), np.array([p[1] for p in use])
    t0 = _fit(lam, ex=ex)
    rng = np.random.default_rng(SEED)
    ts = np.array([_fit(lam[i], ex=ex[i]) for i in (rng.integers(0, len(lam), len(lam)) for _ in range(DRAWS))])
    lo, hi = np.percentile(ts, [16, 84])
    edge = lo <= T_GRID[0] or hi >= T_GRID[-1]
    call = "unconstrained" if edge else "agrees" if lo <= WISE[1] and hi >= WISE[0] else "differs"
    print(f"{len(use)} images at {FIT[0]}-{FIT[1]} um, baseline {REF[0]}-{REF[1]} um; T {t0:.0f} K "
          f"(16-84%: {lo:.0f}-{hi:.0f}) against WISE {WISE[0]:.0f}-{WISE[1]:.0f}; {call}")  # fmt: skip


if __name__ == "__main__":
    main()
