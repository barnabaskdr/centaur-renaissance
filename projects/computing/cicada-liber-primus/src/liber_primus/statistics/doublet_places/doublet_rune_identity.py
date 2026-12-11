"""Which runes form the unsolved pages' surviving doublets, against each rune's share of the text, and how often F (the
solved pages' interrupter) sits next to them.
"""

from collections import Counter

from liber_primus.core import gematria as lp

segs = lp.segments()
streams = [[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED]
freq = Counter(r for s in streams for r in s)
n = sum(freq.values())
dbl = Counter(s[j] for s in streams for j in range(len(s) - 1) if s[j] == s[j + 1])
tot = sum(dbl.values())
# Expected doublets per rune if every rune is suppressed equally: proportional to its squared share.
sq = {r: (freq[r] / n) ** 2 for r in freq}
z = sum(sq.values())
print(f"doublets {tot}; runes {n}")
print("rune  share   doublets  expected-if-uniform-suppression")
chi = 0.0
for r in sorted(freq, key=lambda r: -dbl[r]):
    e = tot * sq[r] / z
    chi += (dbl[r] - e) ** 2 / e
    if dbl[r] or e > 4:
        print(f"{lp.LATIN[r]:3s}  {freq[r] / n:.4f}  {dbl[r]:3d}  {e:5.1f}")
print(f"chi-square over 29 runes {chi:.1f} (df 28; 5% critical about 41.3)")
f_next = sum(
    1
    for s in streams
    for j in range(len(s) - 1)
    if s[j] == s[j + 1] and ((j > 0 and s[j - 1] == lp.F) or (j + 2 < len(s) and s[j + 2] == lp.F))
)
f_rate = sum(
    1
    for s in streams
    for j in range(len(s) - 1)
    if (j > 0 and s[j - 1] == lp.F) or (j + 2 < len(s) and s[j + 2] == lp.F)
) / sum(len(s) - 1 for s in streams)
print(
    f"doublets with an F immediately before or after: {f_next} of {tot} ({f_next / tot:.3f}); "
    f"rate for any adjacent pair {f_rate:.3f}"
)
print(f"F share of unsolved runes {freq[lp.F] / n:.4f}; uniform {1 / 29:.4f}")
