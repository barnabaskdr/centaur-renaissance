"""Round #552: a progressive keyword, k_i = K[i mod m] + s * floor(i / m), shows as an English-shaped difference
histogram at lag m. Unbiased IoC of (c[i+L] - c[i]) mod 29 at lags 2-60 per unsolved segment and pooled; the maximum
z against difference-permuted copies, family-wise. Stages: control (plants under the skip rule), real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.progressive_keyword
"""

import os

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
LAGS = np.arange(2, 61)
COPIES, PLANTS, LEVEL, SHORT = 1000, 20, 0.01, 200


def iocs(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unbiased IoC (flat 1.0) of the lag-L difference histogram, and its pair count, per lag."""
    out, pairs = np.empty(len(LAGS)), np.empty(len(LAGS))
    for j, lag in enumerate(LAGS):
        n = np.bincount((s[lag:] - s[:-lag]) % N, minlength=N).astype(np.float64)
        t = n.sum()
        out[j], pairs[j] = N * (n * (n - 1)).sum() / (t * (t - 1)), t
    return out, pairs


def table(units: list[np.ndarray]) -> np.ndarray:
    """Rows: each unit, then the pair-weighted pool (shift-free, so per-segment steps s do not blur it)."""
    rows = [iocs(u) for u in units]
    pool = sum(i * p for i, p in rows) / sum(p for _, p in rows)
    return np.vstack([i for i, _ in rows] + ([pool] if len(units) > 1 else []))


def test(units: list[np.ndarray], rng: np.random.Generator, copies: int) -> tuple[float, float, str]:
    """Return the largest lag z against difference-permuted copies, family-wise."""
    real = table(units)
    null = np.stack([table([np.array(dshuffle(u, rng=rng)) for u in units]) for _ in range(copies)])
    mu, sd = null.mean(axis=0), null.std(axis=0)
    zr, zn = (real - mu) / sd, ((null - mu) / sd).reshape(copies, -1).max(axis=1)
    r, j = np.unravel_index(zr.argmax(), zr.shape)
    where = f"{'pool' if r == len(units) else f'unit {r}'} lag {int(LAGS[j])} IoC {real[r, j]:.4f}"
    return float(zr.max()), float((zn >= zr.max()).mean()), where


def main() -> None:
    """Run the STAGE env stage: control or real."""
    stage = os.environ["STAGE"]
    rng = np.random.default_rng(552)
    every = [np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED]
    segs = [s for s in every if len(s) >= SHORT]  # a 9-rune segment has no lag-60 pairs
    plain = [r for ws in lp.plain_segments() for w in ws for r in w]
    u = np.bincount(plain, minlength=N) / len(plain)
    d = np.array([sum(u[a] * u[(a + x) % N] for a in range(N)) for x in range(N)])
    print(f"segments {[len(s) for s in segs]}; English difference IoC (no skips) {N * (d**2).sum():.4f}", flush=True)
    found = 0
    for p in range(PLANTS):
        n, m, s = len(segs[int(rng.integers(len(segs)))]), int(rng.integers(4, 61)), int(rng.integers(1, N))
        kw = rng.integers(N, size=m)
        k = (kw[np.arange(2 * n) % m] + s * (np.arange(2 * n) // m)) % N
        start = int(rng.integers(len(plain) - n))
        c = np.array(k1.encipher(plain=plain[start : start + n], k=k, off=0))
        z, pv, where = test([c], rng, 200)
        found += pv < LEVEL
        print(f"plant {p}: n {n}, m {m}, s {s}: z {z:.2f}, p {pv:.3f} ({where})", flush=True)
    print(f"plants found at p < {LEVEL}: {found} of {PLANTS}", flush=True)
    pooled = 0
    for p in range(10):
        m, s = int(rng.integers(4, 61)), int(rng.integers(1, N))
        kw, units = rng.integers(N, size=m), []
        for seg in segs:
            k = (kw[np.arange(2 * len(seg)) % m] + s * (np.arange(2 * len(seg)) // m)) % N
            text = np.take(plain, np.arange(len(seg)) + int(rng.integers(len(plain))), mode="wrap").tolist()
            units.append(np.array(k1.encipher(plain=text, k=k, off=0)))  # the solved text, read cyclically
        z, pv, where = test(units, rng, 200)
        pooled += pv < LEVEL
        print(f"pooled plant {p}: m {m}, s {s}: z {z:.2f}, p {pv:.3f} ({where})", flush=True)
    print(f"pooled plants (one keyword and step, every segment) found: {pooled} of 10", flush=True)
    if stage != "real":
        return
    rules_clean("552")
    z, pv, where = test(segs, rng, COPIES)
    print(f"real: max z {z:.2f}, family-wise p {pv:.4f} ({where}); hit {pv < LEVEL}", flush=True)


if __name__ == "__main__":
    main()
