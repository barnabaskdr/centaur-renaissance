"""Where did the unsolved pages' missing doublets go? Lag-1 difference counts d = c_i - c_(i-1) for every d: a fixed
'bump' rule (shift by delta when a doublet would form) piles the missing mass on d = delta; a re-drawn key spreads
it.
"""

from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp

segs = lp.segments()
streams = [[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED]
d = Counter((s[j] - s[j - 1]) % 29 for s in streams for j in range(1, len(s)))
n = sum(d.values())
missing = n / 29 - d[0]
flat = (n - d[0]) / 28
sd = np.sqrt(flat * (1 - 1 / 28))
print(f"pairs {n}; d=0 observed {d[0]}, uniform {n / 29:.1f}; missing mass {missing:.0f}")
print(
    f"nonzero d expected {flat:.1f} each if the missing mass spreads evenly (sd {sd:.1f}); a single fixed bump would put "
    f"about {flat + missing * 28 / 29:.0f} on one d"
)
for k in range(1, 29):
    print(f"  d {k:2d} ({lp.LATIN[k]:2s}): {d[k]:4d}  z {(d[k] - flat) / sd:+.1f}")
chi = sum((d[k] - flat) ** 2 / flat for k in range(1, 29))
print(
    f"chi-square over d 1-28: {chi:.1f} (df 27; 5% critical about 40.1); largest z {max((d[k] - flat) / sd for k in range(1, 29)):+.1f}"
)
