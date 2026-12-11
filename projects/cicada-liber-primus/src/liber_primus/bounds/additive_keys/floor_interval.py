"""Sampling intervals for the additive-key doublet floor (the solved plaintext's rarest difference share) and for the
unsolved pages' observed doublet rate, and how often a key at the floor would give as few doublets as observed.
Resamples difference pairs, and separately whole solved sections, 10,000 times each with a fixed seed.
"""

from collections import Counter

import numpy as np
from scipy.stats import beta, binom

from liber_primus.core import gematria as lp

N = 29
B = 10_000
rng = np.random.default_rng(seed=3301)
plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
diffs = [np.array([(s[j] - s[j - 1]) % N for j in range(1, len(s))]) for s in plain]
pooled = np.concatenate(diffs)
segs = lp.segments()
unsolved = [[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED]
oc = Counter((s[j] - s[j - 1]) % N for s in unsolved for j in range(1, len(s)))
k, n = oc[0], sum(oc.values())


def floor(d: np.ndarray) -> float:
    """Return the rarest difference step's share."""
    return float(np.bincount(d, minlength=N).min() / len(d))


point = floor(pooled)
by_pair = np.array([floor(rng.choice(pooled, size=len(pooled))) for _ in range(B)])
by_text = np.array(
    [floor(np.concatenate([diffs[i] for i in rng.integers(0, len(diffs), size=len(diffs))])) for _ in range(B)]
)
lo, hi = beta.ppf(0.025, k, n - k + 1), beta.ppf(0.975, k + 1, n - k)
print(f"solved pairs {len(pooled)} in {len(diffs)} sections; floor {point:.4f} ({int(point * len(pooled))} pairs)")
print(f"floor 95% bootstrap by pair: {np.quantile(by_pair, 0.025):.4f}-{np.quantile(by_pair, 0.975):.4f}")
print(f"floor 95% bootstrap by section: {np.quantile(by_text, 0.025):.4f}-{np.quantile(by_text, 0.975):.4f}")
print(f"observed {k} doublets in {n} pairs = {k / n:.4f}; exact 95% interval {lo:.4f}-{hi:.4f}")
print(f"P(<= {k} doublets | rate = floor {point:.4f}) = {binom.cdf(k, n, point):.4f}")
for name, draws in (("pair", by_pair), ("section", by_text)):
    print(f"P(<= {k} doublets) averaged over the {name}-bootstrap floor = {binom.cdf(k, n, draws).mean():.4f}")
