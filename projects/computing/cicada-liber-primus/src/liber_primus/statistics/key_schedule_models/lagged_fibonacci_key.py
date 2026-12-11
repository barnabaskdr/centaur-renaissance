"""Round #227: c_i - a*c_(i-a) - b*c_(i-b) cancels a lagged-Fibonacci key; its coincidence z over lags up to 5 with
every coefficient and up to 12 with +-1, pooled, against difference-permuted copies; ten skip-rule plants gate it.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.lagged_fibonacci_key
"""

import itertools
import sys
import time

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

COPIES, LEVEL, PLANTS, GATE, SHORT = 200, 0.01, 10, 8, 200
FULL = [(a, b, np.arange(1, lp.N)) for a, b in itertools.combinations(range(1, 6), 2)]
SIGNED = [(a, b, np.array([1, lp.N - 1])) for b in range(6, 13) for a in range(1, b)]


def zmax(segs: list[np.ndarray]) -> tuple[float, str]:
    """Return the largest coincidence z over lags and coefficients with its location."""
    best = (-99.0, "")
    for a, b, coef in FULL + SIGNED:
        m = len(coef)
        counts = np.zeros(m * m * lp.N, dtype=np.int64)
        for c in segs:
            x, ya, yb = c[b:], c[b - a : len(c) - a], c[: len(c) - b]
            e = (
                x[None, None, :] - coef[:, None, None] * ya[None, None, :] - coef[None, :, None] * yb[None, None, :]
            ) % lp.N
            idx = (np.arange(m)[:, None, None] * m + np.arange(m)[None, :, None]) * lp.N + e
            counts += np.bincount(idx.ravel(), minlength=m * m * lp.N)
        f = counts.reshape(m * m, lp.N)
        n = f.sum(axis=1)
        pairs = n * (n - 1) / 2
        z = ((f * (f - 1) / 2).sum(axis=1) - pairs / lp.N) / np.sqrt(pairs / lp.N)
        j = int(z.argmax())
        if z[j] > best[0]:
            best = (float(z[j]), f"a {a} b {b} alpha {int(coef[j // m])} beta {int(coef[j % m])}")
    return best


def pvalue(segs: list[np.ndarray], rng: np.random.Generator) -> tuple[float, float, str]:
    """Return the real z, its p against difference-permuted copies and its location."""
    real, where = zmax(segs=segs)
    null = [zmax(segs=[np.array(dshuffle(c, rng=rng)) for c in segs])[0] for _ in range(COPIES)]
    return real, float((np.array(null) >= real).mean()), where


def gromark(primer: np.ndarray, *, a: int, b: int, alpha: int, beta: int, n: int) -> np.ndarray:
    """Generate a gromark key from a primer by the lagged recurrence."""
    k = list(primer)
    while len(k) < n:
        k.append((alpha * k[-a] + beta * k[-b]) % lp.N)
    return np.array(k, dtype=np.int64)


def main() -> None:
    """Test the unsolved segments and gate with ten skip-rule plants."""
    rng = np.random.default_rng(227)
    t = time.time()
    segs = [np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED]
    segs = [c for c in segs if len(c) >= SHORT]
    print(
        f"python {sys.version.split()[0]}; segments {[len(c) for c in segs]}; forms {sum(len(c) ** 2 for _, _, c in FULL + SIGNED)}"
    )
    plain = list(np.resize(np.array([r for ws in lp.plain_segments() for w in ws for r in w]), 3316))
    found = 0
    for j in range(PLANTS):
        a, b, coef = FULL[rng.integers(len(FULL))] if j % 2 else SIGNED[rng.integers(len(SIGNED))]
        alpha, beta = int(rng.choice(coef)), int(rng.choice(coef))
        k = gromark(primer=rng.integers(lp.N, size=b), a=a, b=b, alpha=alpha, beta=beta, n=2 * len(plain))
        c = np.array(k1.encipher(plain=plain, k=k, off=0))
        z, pv, where = pvalue(segs=[c], rng=rng)
        found += pv < LEVEL
        print(f"   plant {j}: a {a} b {b} alpha {alpha} beta {beta}; max z {z:.2f} at {where}; p {pv:.4f}", flush=True)
    gate = found >= GATE
    print(f"plants found {found} of {PLANTS}; gate {gate}", flush=True)
    z, pv, where = pvalue(segs=segs, rng=rng)
    print(
        f"unsolved: max z {z:.2f} at {where}; p {pv:.4f}; {'void' if not gate else f'hit {pv < LEVEL}'}; {time.time() - t:.0f} s"
    )


if __name__ == "__main__":
    main()
