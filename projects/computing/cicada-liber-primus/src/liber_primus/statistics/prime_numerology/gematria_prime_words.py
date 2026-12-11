"""Share of words (and of pages' segments) whose Gematria Primus prime sum is itself prime, on the unsolved pages,
against shuffles of runes that keep word lengths; solved sections for comparison.
"""

import random

import numpy as np

from liber_primus.core import gematria as lp

GP = lp.primes(29)
PRIMES = set(lp.primes(5000))
segs = lp.segments()
rng = random.Random(3301)


def share(words):
    """Return the share of words whose Gematria prime sum is prime."""
    return float(np.mean([sum(GP[r] for r in w) in PRIMES for w in words]))


def test(label, words):
    """Compare the share with rune shuffles that keep word lengths."""
    obs = share(words)
    flat = [r for w in words for r in w]
    null = []
    for _ in range(2000):
        rng.shuffle(flat)
        it = iter(flat)
        null.append(share([[next(it) for _ in w] for w in words]))
    null = np.array(null)
    p_hi = (np.sum(null >= obs) + 1) / (len(null) + 1)
    p_lo = (np.sum(null <= obs) + 1) / (len(null) + 1)
    print(
        f"{label}: words {len(words)}; prime-sum share {obs:.4f}; shuffled {null.mean():.4f} (sd {null.std():.4f}); "
        f"p high {p_hi:.4f}, p low {p_lo:.4f}"
    )


print(f"GP primes {GP[:5]}...{GP[-1]}")
test("unsolved 7-15", [w for i in lp.UNSOLVED for w in segs[i][0]])
for i in lp.UNSOLVED:
    if len(segs[i][0]) > 50:
        test(f"  segment {i}", segs[i][0])
test("solved plaintext (plain and Atbash sections)", [w for ws in lp.plain_segments() for w in ws])
