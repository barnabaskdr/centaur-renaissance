"""Do any two unsolved segments share a key stream at some alignment (messages in depth)? Under any additive key, c1 =
c2 exactly where p1 = p2, so the coincidence rate (Friedman's kappa) rises from 1/29 to the plaintext IoC / 29. Scan
every segment pair and offset (overlap >= 200 runes), and state the overlap a true depth would need to stand out.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.message_depth
"""

import sys
from itertools import combinations

import numpy as np
from scipy.stats import norm

from liber_primus.core import gematria as lp

N = 29
MIN_OVERLAP = 200


def main():
    """Count coincidences at every segment pair and offset and print the strongest z scores."""
    segs = lp.segments()
    streams = {i: np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED if len(segs[i][0]) > 2}
    kappa_p = lp.ioc([r for ws in lp.plain_segments() for w in ws for r in w]) / N
    kappa_r = 1 / N
    print(f"python {sys.version.split()[0]}; segments {sorted(streams)} lengths {[len(s) for s in streams.values()]}")
    print(f"coincidence rate in depth (solved plaintext IoC / 29) {kappa_p:.4f}; random {kappa_r:.4f}")
    zs, rows = [], []
    for (i, x), (j, y) in combinations(streams.items(), 2):
        for off in range(-(len(y) - MIN_OVERLAP), len(x) - MIN_OVERLAP + 1):
            xs, ys = x[max(off, 0) :], y[max(-off, 0) :]
            k = min(len(xs), len(ys))
            hits = int(np.sum(xs[:k] == ys[:k]))
            z = (hits - k * kappa_r) / np.sqrt(k * kappa_r * (1 - kappa_r))
            zs.append(z)
            rows.append((z, hits, k, i, j, off))
    zs = np.array(zs)
    crit = norm.isf(0.05 / len(zs))
    rows.sort(reverse=True)
    print(f"tests {len(zs)}; z mean {zs.mean():+.3f}, sd {zs.std():.3f}; Bonferroni 5% one-sided z {crit:.2f}")
    print("top 5: z, coincidences / overlap, segment pair, offset")
    for z, h, k, i, j, off in rows[:5]:
        print(f"   {z:+.2f}  {h}/{k}  {i}-{j}  off {off}")
    for k in (500, 1000, 2000, 3316):
        ez = k * (kappa_p - kappa_r) / np.sqrt(k * kappa_r * (1 - kappa_r))
        print(f"   expected z of a true depth over {k} runes: {ez:+.2f}")
    # Pooled test of one key restarted at every segment start: offset 0 for all pairs.
    h0 = sum(h for _, h, _, _, _, off in rows if off == 0)
    k0 = sum(k for _, _, k, _, _, off in rows if off == 0)
    z0 = (h0 - k0 * kappa_r) / np.sqrt(k0 * kappa_r * (1 - kappa_r))
    ez0 = k0 * (kappa_p - kappa_r) / np.sqrt(k0 * kappa_r * (1 - kappa_r))
    print(
        f"same key restarted at each segment start (all pairs, offset 0): {h0}/{k0} coincidences, z {z0:+.2f}; "
        f"a shared restarted key would give z about {ez0:+.1f}"
    )
    need = (crit / (kappa_p - kappa_r)) ** 2 * kappa_r * (1 - kappa_r)
    print(f"overlap needed for a true depth to reach the Bonferroni line on average: {need:.0f} runes")


if __name__ == "__main__":
    sys.exit(main())
