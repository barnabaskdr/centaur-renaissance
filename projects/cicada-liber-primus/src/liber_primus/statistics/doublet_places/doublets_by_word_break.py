"""Where the unsolved pages' doublets fall: within words or across word breaks, against each site's pair count."""

import itertools

from liber_primus.core import gematria as lp

segs = lp.segments()
within = across = within_n = across_n = 0
for i in lp.UNSOLVED:
    words = segs[i][0]
    for w in words:
        within_n += len(w) - 1
        within += sum(a == b for a, b in itertools.pairwise(w))
    for a, b in itertools.pairwise(words):
        across_n += 1
        across += a[-1] == b[0]
print(f"within words: {within} doublets of {within_n} adjacent pairs ({within / within_n:.4f})")
print(f"across word breaks: {across} of {across_n} ({across / across_n:.4f}); uniform 1/29 = {1 / 29:.4f}")
