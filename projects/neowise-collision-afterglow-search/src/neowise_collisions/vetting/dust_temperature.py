"""The dust-temperature fit fixed in probe.md on 2026-11-14 before its data is read: the blackbody colour temperature of
each survivor's added W1 and W2 flux during its infrared episode, with a Monte Carlo spread from the visit scatter.
Usage: dust_temperature.py VET_DIR SOURCE_ID...   (reads VET_DIR's flagged_irsa shards; prints one line per star)"""

import csv
import io
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from probe_common.containers import members

from neowise_collisions.vetting.light_curve_review import ok, visits
from neowise_collisions.vetting.optical_dimming import EDGE_D, _episode

ZP_JY = (309.540, 171.787)  # W1, W2 Vega zero points (Jarrett et al. 2011)
LAM_UM = (3.368, 4.618)  # W1, W2 isophotal wavelengths (Wright et al. 2010)
HC_K = 14387.77  # hc/k in micron kelvin
T_GRID = np.linspace(100.0, 5000.0, 4901)
WARM, HOT = (500.0, 1500.0), 2000.0  # kelvin
DRAWS, SEED = 4000, 20261114


def _ratio(t: np.ndarray) -> np.ndarray:
    nu = [1 / lam for lam in LAM_UM]
    return (nu[0] / nu[1]) ** 3 * np.expm1(HC_K * nu[1] / t) / np.expm1(HC_K * nu[0] / t)


def _temp(r: np.ndarray) -> np.ndarray:
    grid = _ratio(T_GRID)  # rises with T
    t = np.interp(r, grid, T_GRID, left=np.nan, right=np.inf)
    return np.where(r <= 0, np.nan, t)


def _star(sid: str, *, rows: list[dict], rng: np.random.Generator) -> None:
    V = visits(rows)
    lo, hi = _episode(V)
    inn = [v for v in V if lo - EDGE_D <= v[0] <= hi + EDGE_D]
    out = [v for v in V if v[0] < lo - 2 * EDGE_D or v[0] > hi + 2 * EDGE_D]
    if len(inn) < 2 or len(out) < 2:
        print(f"{sid}: untested ({len(inn)} in, {len(out)} out)")
        return
    flux = {b: ([ZP_JY[b] * 10 ** (-0.4 * v[b + 1]) for v in inn], [ZP_JY[b] * 10 ** (-0.4 * v[b + 1]) for v in out])
            for b in (0, 1)}  # fmt: skip
    ex, draws = [], []
    for b in (0, 1):
        fi, fo = flux[b]
        k = (1 / len(fi) + 1 / len(fo)) ** 0.5
        sig = 1.4826 * float(st.median(abs(f - st.median(fo)) for f in fo)) * k
        d = float(st.median(fi) - st.median(fo))
        ex.append(d)
        draws.append(d + sig * rng.standard_normal(DRAWS))
    t0 = float(_temp(np.array([ex[0] / ex[1]]))[0]) if ex[1] > 0 else float("nan")
    ts = _temp(np.where(draws[1] > 0, draws[0] / draws[1], -1.0))
    lo16, hi84 = np.nanpercentile(np.where(np.isnan(ts), 0.0, ts), [16, 84])
    call = ("hot" if lo16 > HOT else "cool" if hi84 < WARM[0] else "warm" if WARM[0] <= lo16 and hi84 <= WARM[1]
            else "unconstrained")  # fmt: skip
    print(f"{sid}: episode MJD {lo:.0f}-{hi:.0f}, {len(inn)} in / {len(out)} out; excess W1 {1e3 * ex[0]:.2f} mJy, "
          f"W2 {1e3 * ex[1]:.2f} mJy; T {t0:.0f} K (16-84%: {lo16:.0f}-{hi84:.0f}); {call}")  # fmt: skip


def main() -> None:
    """Fit the frozen colour temperature for each named survivor."""
    vet, sids = Path(sys.argv[1]), sys.argv[2:]
    by: dict[str, list[dict]] = defaultdict(list)
    for _, blob in members(vet / "flagged_irsa", "flagged_*.csv"):
        for r in csv.DictReader(io.StringIO(blob.decode())):
            if r["sid"] in sids and ok(r):
                by[r["sid"]].append(r)
    rng = np.random.default_rng(SEED)
    for sid in sids:
        _star(sid, rows=by[sid], rng=rng)


if __name__ == "__main__":
    main()
