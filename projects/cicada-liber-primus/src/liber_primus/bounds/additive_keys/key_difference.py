"""Can a structured key stream alone explain the unsolved pages' doublet deficit? For c = p + k (or p - k, k - p) the
lag-1 ciphertext difference is the plaintext difference plus or minus the key difference, a convolution; compare
each key family's predicted difference distribution and doublet rate with the observed one.
Usage: lab.py run cicada-liber-primus liber_primus.bounds.additive_keys.key_difference
"""

import itertools
import math
import sys
from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp

N = 29
LENGTH = 15000
segs = lp.segments()


def dist(diffs):
    """Return the normalised distribution of differences taken mod 29."""
    c = Counter(d % N for d in diffs)
    v = np.array([c[k] for k in range(N)], dtype=float)
    return v / v.sum()


def families():
    """Return the named candidate key streams (primes, totients, Fibonacci, squares and others)."""
    pr = lp.primes(LENGTH + 1)
    fib = [0, 1]
    while len(fib) < LENGTH + 1:
        fib.append((fib[-1] + fib[-2]) % N)
    return {
        "primes": pr,
        "phi(primes)": [p - 1 for p in pr],
        "naturals n": list(range(1, LENGTH + 2)),
        "phi(n)": [lp.phi(n) for n in range(1, LENGTH + 2)],
        "Fibonacci": fib,
        "squares": [n * n for n in range(1, LENGTH + 2)],
        "triangular": [n * (n + 1) // 2 for n in range(1, LENGTH + 2)],
        "prime gaps": [b - a for a, b in itertools.pairwise(pr)] + [2],
        "GP prime of n mod 29": [lp.primes(N)[n % N] for n in range(LENGTH + 1)],
    }


def main():
    """Compare each key family predicted difference distribution and doublet share with the observed ones."""
    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    dp = dist([s[j] - s[j - 1] for s in plain for j in range(1, len(s))])
    unsolved = [[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED]
    obs_counts = Counter((s[j] - s[j - 1]) % N for s in unsolved for j in range(1, len(s)))
    n = sum(obs_counts.values())
    obs = np.array([obs_counts[k] for k in range(N)], dtype=float)
    print(
        f"plaintext doublet share {dp[0]:.4f}; observed ciphertext doublet share {obs[0] / n:.4f}; uniform {1 / N:.4f}"
    )
    print("key family, sign: predicted doublet share; chi-square of predicted vs observed differences (df 28)")
    for name, seq in families().items():
        dk = dist([b - a for a, b in itertools.pairwise(seq)])
        for sign, label in ((1, "c = p + k"), (-1, "c = p - k")):
            pred = np.array(
                [
                    sum(dp[a] * dk[(b - sign * a) % N] if sign == 1 else dp[a] * dk[(a - b) % N] for a in range(N))
                    for b in range(N)
                ]
            )
            chi = float(np.sum((obs - n * pred) ** 2 / (n * pred)))
            print(f"  {name:22s} {label}: doublet {pred[0]:.4f}; chi-square {chi:9.1f}")
    print(
        f"reference: chi-square of a uniform prediction {float(np.sum((obs - n / N) ** 2 / (n / N))):.1f}; "
        f"5% critical value about {28 + 1.645 * math.sqrt(56):.1f}"
    )


if __name__ == "__main__":
    sys.exit(main())
