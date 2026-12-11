"""Per-segment check of a lag-k ciphertext autokey on the unsolved pages: IoC x29 of c_i -/+ c_(i-k) for k 1-30, and
the repeat-rate z at multiples of 11.
"""

from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp

segs = lp.segments()


def ioc29(s):
    """Return the IoC x 29 of a rune sequence."""
    c = Counter(s)
    n = len(s)
    return sum(v * (v - 1) for v in c.values()) / (n * (n - 1)) * 29


for i in (8, 15):
    s = [r for w in segs[i][0] for r in w]
    print(f"segment {i}: runes {len(s)}, IoC {ioc29(s):.3f}")
    for sign, name in ((-1, "minus"), (1, "plus")):
        vals = [(k, ioc29([(s[j] + sign * s[j - k]) % 29 for j in range(k, len(s))])) for k in range(1, 31)]
        top = sorted(vals, key=lambda kv: -kv[1])[:4]
        print(f"  {name}: top lags by difference IoC {[(k, round(v, 3)) for k, v in top]}")
    q = sum(v * (v - 1) for v in Counter(s).values()) / (len(s) * (len(s) - 1))
    for lag in (11, 22, 33, 44):
        obs = sum(a == b for a, b in zip(s, s[lag:], strict=False))
        mu = (len(s) - lag) * q
        print(f"  lag {lag}: observed {obs} expected {mu:.1f} z {(obs - mu) / np.sqrt(mu * (1 - q)):+.1f}")
