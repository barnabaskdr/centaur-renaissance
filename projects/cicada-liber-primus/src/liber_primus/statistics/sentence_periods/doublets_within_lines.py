"""Roadmap #054: the power of #053.2's residue test against weaker cycles, and where surviving doublets sit within the
drawn lines of the unsolved pages.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.doublets_within_lines
"""

import sys

import numpy as np
from scipy.stats import ks_2samp

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_places import doublets_at_breaks as bd
from liber_primus.statistics.sentence_periods import doublets_at_sentence_ends as be
from liber_primus.statistics.sentence_periods import period_final_runes as bf

FACTORS = (1.5, 2.0, 3.0, 5.0)
SETS = 100
PLANTS = 1_000
POWER = 0.8
TAIL = 0.8
ALPHA = 0.01


def curve(streams: list[list[int]], rng) -> None:
    """Print the residue-test power curve against weaker cycles."""
    pairs = np.concatenate([np.arange(len(s) - 1) for s in streams])
    n = sum(s[j] == s[j + 1] for s in streams for j in range(len(s) - 1))
    null = np.array([rng.choice(pairs, size=n, replace=False) for _ in range(bf.NULLS)])
    expect = {k: np.bincount(pairs % k, minlength=k) / len(pairs) * n for k in bf.PERIODS}
    dist = {k: np.sort(bf.chi(pos=null, k=k, expect=expect[k])) for k in bf.PERIODS}
    print(f"BG1 survivors {n}; null sets {bf.NULLS}; threshold {bf.ALPHA:.5f}; detection share per factor r:")
    for k in bf.PLANTED:
        found, smallest = [], None
        for r in FACTORS:
            hits = 0
            for _ in range(SETS):
                weight = np.where(np.isin(pairs % k, rng.choice(k, size=k // 2, replace=False)), r, 1.0)
                pos = rng.choice(pairs, size=n, replace=False, p=weight / weight.sum())
                p = min(
                    (1 + bf.NULLS - np.searchsorted(dist[q], bf.chi(pos=pos[None, :], k=q, expect=expect[q])[0]))
                    / (bf.NULLS + 1)
                    for q in bf.PERIODS
                )
                hits += p < bf.ALPHA
            found.append(hits / SETS)
            if smallest is None and hits / SETS >= POWER:
                smallest = r
        print(f"   k {k}: " + ", ".join(f"r {r} {f:.2f}" for r, f in zip(FACTORS, found, strict=True)))
        print(f"   smallest r detected in {POWER} of sets: {smallest}")


def within(rng) -> None:
    """Place the surviving doublets by relative position within the drawn lines."""
    pos, hit = [], []
    for _, ls in bd.pages():
        for line in ls:
            for j in range(len(line) - 1):
                pos.append((j + 0.5) / (len(line) - 1))
                hit.append(line[j] == line[j + 1])
    pos, hit = np.array(pos), np.array(hit)
    n = int(hit.sum())
    tail = np.flatnonzero(pos >= TAIL)
    detected = 0
    for _ in range(PLANTS):
        half = n // 2
        planted = np.concatenate([pos[rng.choice(tail, size=half)], pos[rng.choice(len(pos), size=n - half)]])
        detected += ks_2samp(planted, pos).pvalue < ALPHA
    power = detected / PLANTS
    p = float(ks_2samp(pos[hit], pos).pvalue)
    print(f"BG2 within-line pairs {len(pos)}, survivors {n}; power for half in the last fifth {power:.3f}")
    print(f"   survivor median position {np.median(pos[hit]):.3f} against {np.median(pos):.3f}; KS p {p:.4f}")
    print(f"   last-fifth share {np.mean(pos[hit] >= TAIL):.3f} against {np.mean(pos >= TAIL):.3f}")
    print(f"   cluster {p < ALPHA}; planted cluster excluded {power >= POWER and p >= ALPHA}")


def main() -> None:
    """Run the power curve and the within-line placement."""
    rng = np.random.default_rng(3301)
    segs = lp.segments()
    streams = [s for s in ([r for w in segs[i][0] for r in w] for i in lp.UNSOLVED) if len(s) > be.MIN_RUNES]
    print(f"python {sys.version.split()[0]}; segments {len(streams)}")
    curve(streams=streams, rng=rng)
    within(rng=rng)


if __name__ == "__main__":
    main()
