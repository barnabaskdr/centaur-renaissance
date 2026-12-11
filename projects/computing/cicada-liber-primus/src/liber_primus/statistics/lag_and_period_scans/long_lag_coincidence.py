"""Round #200: pooled coincidence z at lags 61-1,000 over the unsolved segments; plants are doublet-free chains cut
into geometric runs (mean 1/0.19) whose ends must differ from the rune D later, one D shared by every segment.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.long_lag_coincidence
"""

import sys
import time

import numpy as np

from liber_primus.core import gematria as lp

LAGS, JOIN, Z, PLANTS, GATE = np.arange(61, 1001), 0.19, 4.25, 10, 8


def scan(segs: list[np.ndarray]) -> np.ndarray:
    """Return the pooled coincidence z at each lag, against each segment's own rune frequencies."""
    obs, exp, var = np.zeros(len(LAGS)), np.zeros(len(LAGS)), np.zeros(len(LAGS))
    for c in segs:
        q = ((np.bincount(c, minlength=lp.N) / len(c)) ** 2).sum()
        for j, lag in enumerate(LAGS):
            m = len(c) - lag
            if m > 0:
                obs[j] += (c[lag:] == c[:-lag]).sum()
                exp[j] += m * q
                var[j] += m * q * (1 - q)
    return (obs - exp) / np.sqrt(var)


def plant(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Build a doublet-free chain cut into geometric runs whose ends differ from the rune D later."""
    start = np.r_[True, rng.random(n - 1) < JOIN]
    ends = np.flatnonzero(np.r_[start[1:], False]) + d
    banned = dict.fromkeys(ends[ends < n].tolist())
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        while True:
            v = int(rng.integers(lp.N))
            if i and not start[i] and v == y[i - 1]:
                continue
            if i in banned and v == y[i - d]:
                continue
            break
        y[i] = v
    return y


def main() -> None:
    """Compare the pooled coincidence z at lags 61-1,000 with the shared-D plants."""
    rng = np.random.default_rng(200)
    t = time.time()
    segs = [np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED]
    segs = [s for s in segs if len(s) >= 200]
    print(f"python {sys.version.split()[0]}; segments {[len(s) for s in segs]}; lags 61-1000")
    found = 0
    for _ in range(PLANTS):
        d = int(rng.integers(61, 1001))
        p = [plant(n=len(s), d=d, rng=rng) for s in segs]
        z = scan(segs=p)
        share = np.mean(np.concatenate([x[1:] == x[:-1] for x in p]))
        found += z[d - 61] <= -Z
        print(f"   plant D {d}: z there {z[d - 61]:.2f}; doublet share {share:.4f}", flush=True)
    gate = found >= GATE
    print(f"power: {found} of {PLANTS}; {'decidable' if gate else 'undecidable'}")
    z = scan(segs=segs)
    low = np.argsort(z)[:5]
    print(f"real: min z {z.min():.2f} at lag {LAGS[z.argmin()]}; max z {z.max():.2f} at lag {LAGS[z.argmax()]}")
    print(f"real: lowest five {[(int(LAGS[i]), round(float(z[i]), 2)) for i in low]}; sd {z.std():.2f}")
    hits = [int(LAGS[i]) for i in np.flatnonzero(z <= -Z)]
    print(f"hits: {(hits if gate else 'power below the gate') or 'none'}; finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
