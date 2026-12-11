"""Repeat rate c_i == c_(i+lag) for lags 1-60 on the unsolved pages, with the binomial expectation from within-segment
rune frequencies, and the lag-11 count per segment.
"""

from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp

segs = lp.segments()
unsolved = {i: [r for w in segs[i][0] for r in w] for i in lp.UNSOLVED}
unsolved = {i: s for i, s in unsolved.items() if len(s) > 50}


def expected(s, lag):
    """Return the binomial mean and variance of lag matches from the rune frequencies."""
    c = Counter(s)
    n = len(s)
    q = sum(v * (v - 1) for v in c.values()) / (n * (n - 1))
    return (n - lag) * q, (n - lag) * q * (1 - q)


zs = []
for lag in range(1, 61):
    obs = sum(sum(a == b for a, b in zip(s, s[lag:], strict=False)) for s in unsolved.values())
    mu = sum(expected(s, lag)[0] for s in unsolved.values())
    var = sum(expected(s, lag)[1] for s in unsolved.values())
    zs.append((lag, obs, mu, (obs - mu) / np.sqrt(var)))
print("lags with |z| >= 2.5 (60 lags tested; under the null about 0.7 such lags expected):")
for lag, obs, mu, z in zs:
    if abs(z) >= 2.5:
        print(f"  lag {lag}: observed {obs}, expected {mu:.1f}, z {z:+.1f}")
print(f"lags 2-60: z mean {np.mean([z for *_, z in zs[1:]]):+.2f}, sd {np.std([z for *_, z in zs[1:]]):.2f}")
print("lag 11 per segment:")
for i, s in unsolved.items():
    obs = sum(a == b for a, b in zip(s, s[11:], strict=False))
    mu, var = expected(s, 11)
    print(f"  segment {i}: runes {len(s)} observed {obs} expected {mu:.1f} z {(obs - mu) / np.sqrt(var):+.1f}")
