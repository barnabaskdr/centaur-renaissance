"""Two referee simulations frozen in probe.md on 2026-12-08, post hoc on series already read. carry: the difference
test's false-pass rate on memory-free indices when the benchmark carries part of earlier summers at each real series'
lag-one value. chance: the window test's chance rate of a 14-40 year trailing optimum, by grid share and surrogates.
Arguments: carry|chance DL_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from weather_memory.core import difference_test as memory_diff
from weather_memory.core.lowland_difference_test import index
from weather_memory.core.lowland_oak_sizes import size
from weather_memory.core.memory_window_test import SEED
from weather_memory.replications import song_window_placebo as song
from weather_memory.report.referee_checks import Design

SIMS, SIM_PERMS, ALPHA = 400, 500, 0.05
SURROGATES = 1000
SONG_GAIN = 0.0103  # Song's trailing gain in tau, +5.4% of 0.190, as test A reproduced it


def _rows(*, dl: Path) -> dict[str, pd.DataFrame]:
    alpine, b2006 = memory_diff.load(dl=dl, col=5), memory_diff.load(dl=dl, col=8)
    out = {f"{c} Alpine": alpine[alpine["country"] == c] for c in ("CH", "CZ")}
    out["CZ Buentgen 2006"] = b2006[b2006["country"] == "CZ"]
    out["CZ Czech oak"] = index(dl=dl, region="CZ").merge(size(dl=dl, code="Cze"), on="year")
    return {k: v[["year", "month", "index", "z"]].sort_values("year").reset_index(drop=True) for k, v in out.items()}


# Benchmark = a * AR(1) filter of the true summers + white noise: lag-one a^2 phi, R2 with the truth a^2 (1 - phi^2).
def _carry_weights(*, lag1: float, r2: float) -> tuple[float, float]:
    phi = (-r2 + np.sqrt(r2**2 + 4 * lag1**2)) / (2 * lag1)
    return float(phi), float(np.sqrt(lag1 / phi))


def _benchmark(rng: np.random.Generator, *, truth: np.ndarray, phi: float, a: float) -> np.ndarray:
    f = np.empty(len(truth))
    f[0] = truth[0]
    for i in range(1, len(truth)):
        f[i] = phi * f[i - 1] + np.sqrt(1 - phi**2) * truth[i]
    b = a * f + np.sqrt(1 - a**2) * rng.standard_normal(len(truth))
    return (b - b.mean()) / b.std()


def carry(dl: Path) -> None:
    """Print per row the matched carry-over benchmark and the false-pass rate on memory-free indices."""
    rng = np.random.default_rng(SEED)
    for name, g in _rows(dl=dl).items():
        z, idx = g["z"].to_numpy(), g["index"].to_numpy()
        lag1 = float(np.corrcoef(z[:-1], z[1:])[0, 1])
        r2 = float(np.corrcoef(z, idx)[0, 1] ** 2)
        phi, a = _carry_weights(lag1=max(lag1, 0.01), r2=r2)
        passed, lags, fits = 0, [], []
        for _ in range(SIMS):
            truth = rng.standard_normal(len(g))
            bench = _benchmark(rng, truth=truth, phi=phi, a=a)
            syn = np.round(truth * idx.std() * 3) / 3
            lags.append(np.corrcoef(bench[:-1], bench[1:])[0, 1])
            fits.append(np.corrcoef(bench, syn)[0, 1] ** 2)
            design = Design(g.assign(z=bench), cap=20, density=False)
            passed += design.run(syn, rng=rng, perms=SIM_PERMS, boot=False)["p"] < ALPHA
        share = passed / SIMS
        se = np.sqrt(share * (1 - share) / SIMS)
        lo, hi = share - 1.96 * se, share + 1.96 * se
        verdict = "MISCALIBRATED" if lo > ALPHA else "CALIBRATED"
        print(f"{name}: real lag-1 {lag1:+.3f}, R2 {r2:.3f}; carry phi {phi:.3f}, a {a:.3f}; simulated lag-1 "
              f"{np.mean(lags):+.3f}, R2 {np.mean(fits):.3f}; false-pass rate {share:.3f} (95% CI {lo:.3f} to "
              f"{hi:.3f}): {verdict}")  # fmt: skip


def _phase_surrogate(rng: np.random.Generator, *, x: np.ndarray) -> np.ndarray:
    spec = np.fft.rfft(x - x.mean())
    phases = np.exp(2j * np.pi * rng.random(len(spec)))
    phases[0] = 1.0
    if len(x) % 2 == 0:
        phases[-1] = 1.0
    return np.fft.irfft(spec * phases, n=len(x)) + x.mean()


def chance(dl: Path) -> None:
    """Print the grid share of 14-40 year windows and how often phase-randomised benchmarks peak there."""
    df = song.load(dl=dl)
    n, h = df["n"].to_numpy(), df["h"].to_numpy()
    have = np.flatnonzero(~np.isnan(h) & ~np.isnan(n))
    m = max(int(np.log2(len(have))), 2)
    valid = song.WINDOWS[m + 2 < song.WINDOWS]
    band = (valid >= song.OPT_LO) & (valid <= song.OPT_HI)
    grid = band.mean()
    print(f"grid: {band.sum()} of {len(valid)} valid windows in {song.OPT_LO}-{song.OPT_HI} years, share {grid:.3f}")
    full = np.flatnonzero(~np.isnan(n))
    span = n[full[0] : full[-1] + 1]
    if np.isnan(span).any():
        print("verdict: VOID (benchmark has gaps inside its span)")
        return
    rng = np.random.default_rng(SEED + 2)
    hits, hits_gain, big = 0, 0, 0
    for _ in range(SURROGATES):
        sur = n.copy()
        sur[full[0] : full[-1] + 1] = _phase_surrogate(rng, x=span)
        tau0 = kendalltau(h[have], sur[have]).statistic
        t = song._taus(h=h, filt=song._curve(n=sur, m=m, forward=False), idx=have)
        k = int(np.nanargmax(t))
        inband = song.OPT_LO <= song.WINDOWS[k] <= song.OPT_HI
        hits += inband
        hits_gain += inband and t[k] > tau0
        big += t[k] - tau0 >= SONG_GAIN
    rate, rate_gain = hits / SURROGATES, hits_gain / SURROGATES
    print(f"surrogates: {SURROGATES}; trailing peak in band {rate:.3f}, in band above tau0 {rate_gain:.3f}; gain at "
          f"least Song's {SONG_GAIN} in {big / SURROGATES:.3f}")  # fmt: skip
    verdict = "ABOVE CHANCE" if max(grid, rate_gain) < 0.5 else "NOT ABOVE CHANCE"
    print(f"verdict: the frozen 50% line is {verdict} (largest chance rate {max(grid, rate_gain):.3f})")


if __name__ == "__main__":
    {"carry": carry, "chance": chance}[sys.argv[1]](Path(sys.argv[2]))
