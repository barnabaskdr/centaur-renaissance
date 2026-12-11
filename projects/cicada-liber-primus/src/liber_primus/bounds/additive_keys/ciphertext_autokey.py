"""Doublet-suppressing families on the unsolved Liber Primus pages: the repeat rate at lags 1-12 against shuffles, and
whether lag-k ciphertext differences (ciphertext autokey, p = c_i -/+ c_(i-k) - key) carry plaintext-like IoC.
"""

import random
from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp

segs = lp.segments()
flat = {i: [lp.IDX[r] if isinstance(r, str) else r for w in segs[i][0] for r in w] for i in range(len(segs))}


def repeats(s, *, lag):
    """Count positions where a rune equals the rune lag places earlier."""
    return sum(a == b for a, b in zip(s, s[lag:], strict=False))


def ioc29(s):
    """Return the index of coincidence of a rune sequence, scaled by the 29-rune alphabet."""
    c = Counter(s)
    n = len(s)
    return sum(v * (v - 1) for v in c.values()) / (n * (n - 1)) * 29


rng = random.Random(3301)
unsolved = {i: flat[i] for i in lp.UNSOLVED if len(flat[i]) > 50}
u = [r for s in unsolved.values() for r in s]
plain = [r for ws in lp.plain_segments() for w in ws for r in w]
print(
    f"unsolved runes {len(u)} in {len(unsolved)} segments; solved plaintext runes {len(plain)}, IoC x29 {ioc29(plain):.3f}"
)

print("\n== repeat rate c_i == c_(i+lag), within segments, against 200 within-segment shuffles")
for lag in range(1, 13):
    obs = sum(repeats(s, lag=lag) for s in unsolved.values())
    null = []
    for _ in range(200):
        tot = 0
        for s in unsolved.values():
            sh = s[:]
            rng.shuffle(sh)
            tot += repeats(sh, lag=lag)
        null.append(tot)
    z = (obs - np.mean(null)) / np.std(null)
    print(f"lag {lag:2d}: observed {obs:4d}; null mean {np.mean(null):6.1f} sd {np.std(null):4.1f}; z {z:+6.1f}")

print("\n== lag-k differences as candidate autokey plaintext (IoC x29; English runes about 1.28, random 1.00)")
for lag in range(1, 9):
    for sign, name in ((-1, "c_i - c_(i-k)"), (1, "c_i + c_(i-k)")):
        d = [(s[j] + sign * s[j - lag]) % 29 for s in unsolved.values() for j in range(lag, len(s))]
        top = Counter(d).most_common(3)
        low = sorted(Counter(d).items(), key=lambda kv: kv[1])[:3]
        print(f"lag {lag} {name}: IoC {ioc29(d):.3f}; commonest {top}; rarest {low}")

pf = np.array([Counter(plain)[k] for k in range(29)], dtype=float)
pf /= pf.sum()
d1 = [(s[j] - s[j - 1]) % 29 for s in unsolved.values() for j in range(1, len(s))]
df = np.array([Counter(d1)[k] for k in range(29)], dtype=float)
df /= df.sum()
best = max(range(29), key=lambda k: np.corrcoef(np.roll(pf, k), df)[0, 1])
print(
    f"\nlag-1 difference distribution vs solved plaintext rune frequencies, best shift {best}: "
    f"r {np.corrcoef(np.roll(pf, best), df)[0, 1]:+.3f}"
)
print(
    f"difference 0 (doublets) share {df[0]:.4f}; uniform 0.0345; rarest plaintext rune share {pf.min():.4f} "
    f"({lp.LATIN[int(pf.argmin())]})"
)
