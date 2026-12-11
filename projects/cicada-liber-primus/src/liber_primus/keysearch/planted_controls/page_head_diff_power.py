"""Power check, run on solved plaintext only: could the non-zero difference shape of aligned page heads confirm the
page-head coincidence excess independently of the zero bin? Statistic: log-likelihood ratio of English p1 - p2
differences against uniform over the 28 non-zero values; 215 pairs x 50 runes, a fraction f of positions in depth.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.page_head_diff_power
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp

N = 29
PAIRS, HEAD, SIMS = 215, 50, 2000
RNG = np.random.default_rng(4090)


def main():
    """Simulate the non-zero-difference LLR at several in-depth fractions and report its power."""
    flat = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    u = np.bincount(flat, minlength=N) / len(flat)
    d = np.array([sum(u[a] * u[(a - k) % N] for a in range(N)) for k in range(N)])
    nz = d[1:] / d[1:].sum()
    llr = np.log(nz * 28)
    print(
        f"python {sys.version.split()[0]}; English non-zero difference KL vs uniform {float((nz * llr).sum()):.5f} nats"
    )
    n = PAIRS * HEAD
    crit = 0.0
    for f in (0.0, 0.24, 0.67, 1.0):
        stats = []
        for _ in range(SIMS):
            depth = RNG.random(n) < f
            vals = np.where(depth, RNG.choice(np.arange(N), size=n, p=d), RNG.integers(0, N, size=n))
            v = vals[vals != 0]
            stats.append(float(llr[v - 1].sum()))
        stats = np.array(stats)
        if f == 0.0:
            crit = np.percentile(stats, 95)
        print(
            f"   fraction in depth {f:.2f}: LLR mean {stats.mean():+.2f}, sd {stats.std():.2f}; power at the null's 95th "
            f"percentile {np.mean(stats > crit):.3f}"
        )


if __name__ == "__main__":
    sys.exit(main())
