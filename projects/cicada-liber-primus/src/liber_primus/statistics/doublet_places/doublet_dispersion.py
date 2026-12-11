"""Are the unsolved pages' 86 doublets evenly dispersed? Per-segment counts against length (chi-square, by simulation),
and gaps between doublets against the geometric gaps of a constant rate.
"""

import random

import numpy as np

from liber_primus.core import gematria as lp

segs = lp.segments()
streams = {i: [r for w in segs[i][0] for r in w] for i in lp.UNSOLVED}
streams = {i: s for i, s in streams.items() if len(s) > 50}
pos, offset, counts, pairs = [], 0, {}, {}
for i, s in streams.items():
    hits = [offset + j for j in range(len(s) - 1) if s[j] == s[j + 1]]
    pos += hits
    counts[i], pairs[i] = len(hits), len(s) - 1
    offset += len(s) - 1
total, n = len(pos), sum(pairs.values())
rate = total / n
exp = {i: pairs[i] * rate for i in pairs}
chi = sum((counts[i] - exp[i]) ** 2 / exp[i] for i in counts)
rng = random.Random(3301)
sims = []
for _ in range(10000):
    draw = rng.sample(range(n), total)
    c = dict.fromkeys(pairs, 0)
    edges = np.cumsum([pairs[i] for i in pairs])
    for d in draw:
        c[list(pairs)[int(np.searchsorted(edges, d, side="right"))]] += 1
    sims.append(sum((c[i] - exp[i]) ** 2 / exp[i] for i in c))
print(f"doublets {total} over {n} adjacent pairs, rate {rate:.4f}")
for i in counts:
    print(f"  segment {i}: {counts[i]} doublets, expected {exp[i]:.1f} at a constant rate")
print(f"chi-square {chi:.2f}; simulated p {(np.sum(np.array(sims) >= chi) + 1) / 10001:.4f}")
gaps = np.diff(sorted(pos))
print(
    f"gaps between doublets: mean {gaps.mean():.1f}, sd {gaps.std():.1f}; geometric at this rate: mean {1 / rate:.1f}, "
    f"sd {np.sqrt(1 - rate) / rate:.1f}; coefficient of variation {gaps.std() / gaps.mean():.2f} (1.00 for random)"
)
print(f"gaps under 10 runes: {int(np.sum(gaps < 10))}; expected {len(gaps) * (1 - (1 - rate) ** 9):.1f}")
