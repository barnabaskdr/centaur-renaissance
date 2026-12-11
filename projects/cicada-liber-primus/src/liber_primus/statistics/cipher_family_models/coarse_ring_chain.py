"""Round #496: a chain on a ring finer than 29, read through floor(29 s / M), every step at least delta of a bin. Delta
from 86 doublets gives a shortfall of delta^2/2 at steps +-1. T counts those steps; plants simulate the real-valued
chain.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.coarse_ring_chain
"""

import os

import numpy as np

from liber_primus.core import gematria as lp

N, DRAWS, PLANTS = lp.N, 20_000, 2_000


def steps() -> np.ndarray:
    """Return the mod-29 steps between successive runes of every unsolved segment."""
    out = []
    for i in lp.UNSOLVED:
        c = np.array([r for w in lp.segments()[i][0] for r in w])
        out.append((c[1:] - c[:-1]) % N)
    return np.concatenate(out)


def delta(pairs: int, doublets: int) -> float:
    """Return the minimum step delta that reproduces the doublet share, by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        d = (lo + hi) / 2
        lo, hi = (d, hi) if (1 - d) ** 2 / (N - 2 * d) > doublets / pairs else (lo, d)
    return lo


def main() -> None:
    """Compare the real count of unit steps with the null line and with simulated chains."""
    d = steps()
    pairs, doublets = len(d), int((d == 0).sum())
    dl = delta(pairs, doublets)
    print(f"pairs {pairs}; doublets {doublets}; delta {dl:.4f}; predicted shortfall {dl**2 / 2:.4f}", flush=True)
    rng = np.random.default_rng(496)
    rest = pairs - doublets
    null = rng.binomial(rest, 2 / 28, DRAWS)
    line = int(np.quantile(null, 0.01))
    plants = []
    for _ in range(PLANTS):
        s = rng.random() * N + np.cumsum(rng.uniform(dl, N - dl, pairs + 1))
        r = np.floor(s % N).astype(int)
        t = (r[1:] - r[:-1]) % N
        plants.append(int(((t == 1) | (t == N - 1)).sum()))
    p = np.array(plants)
    print(f"flat T mean {null.mean():.1f}, 1% line {line}; plant T mean {p.mean():.1f}, sd {p.std():.1f}", flush=True)
    print(f"plant power {(p < line).mean():.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    n1, n28 = int((d == 1).sum()), int((d == N - 1).sum())
    real = n1 + n28
    print(f"#496 real T {real} (+1 {n1}, -1 {n28}), line {line}, flat p {(null <= real).mean():.4f}", flush=True)
    print("step counts:", np.bincount(d, minlength=N).tolist(), flush=True)


if __name__ == "__main__":
    main()
