"""Doublet rate, IoC and periodic IoC of solved and unsolved segments, with a shuffled-rune null for doublets."""

import itertools
import random

import numpy as np

from liber_primus.core import gematria as lp

segs = lp.segments()
flat = {i: [r for w in segs[i][0] for r in w] for i in range(len(segs))}


def doublets(s):
    """Return the number of adjacent equal runes."""
    return sum(a == b for a, b in itertools.pairwise(s))


def periodic_ioc(s, *, period):
    """Return the mean IoC over the columns of the given period."""
    return float(np.mean([lp.ioc(s[k::period]) for k in range(period) if len(s[k::period]) > 1]))


rng = random.Random(3301)
groups = (
    ("solved plaintext (plain, Atbash deciphered)", [r for ws in lp.plain_segments() for w in ws for r in w]),
    ("solved vigenere/totient", [r for i in (1, 5, 16) for r in flat[i]]),
    ("unsolved 7-15", [r for i in lp.UNSOLVED for r in flat[i]]),
)
for label, s in groups:
    d = doublets(s)
    null = []
    for _ in range(1000):
        sh = s[:]
        rng.shuffle(sh)
        null.append(doublets(sh))
    print(
        f"{label}: runes {len(s)} ioc {lp.ioc(s):.3f} doublets {d} (rate {d / (len(s) - 1):.4f}; shuffled null mean {np.mean(null):.1f}, min {min(null)}, max {max(null)}, n=1000)"
    )
u = [r for i in lp.UNSOLVED for r in flat[i]]
print("unsolved periodic IoC (mean column IoC x 29), periods 1-30:")
print("  " + " ".join(f"{p}:{periodic_ioc(u, period=p):.3f}" for p in range(1, 31)))
for i in lp.UNSOLVED:
    s = flat[i]
    best = max(range(2, 31), key=lambda p: periodic_ioc(s, period=p)) if len(s) > 100 else None
    tag = f" best period {best} ioc {periodic_ioc(s, period=best):.3f}" if best else ""
    print(f"seg {i}: runes {len(s)} ioc {lp.ioc(s):.3f} doublets {doublets(s)} expected~{(len(s) - 1) / 29:.1f}{tag}")
d = [(b - a) % 29 for a, b in itertools.pairwise(u)]
c = np.bincount(d, minlength=29)
print(
    f"unsolved consecutive differences (c[i+1]-c[i] mod 29): min count {c.min()} at {int(c.argmin())}, max {c.max()} at {int(c.argmax())}, expected {len(d) / 29:.1f}"
)
dz = [x for x in d if x != 0]
print(
    f"unsolved difference-stream ioc {lp.ioc(d):.3f}; with zero differences removed, ioc over 28 values x29 {lp.ioc(dz):.3f}"
)
