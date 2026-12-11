"""Round #238: the unsolved doublets' places in words (0 for a pair spanning a break, then 1-5 and 6+) scored by the
log-likelihood ratio of the rare runes' places in #008.2's English texts against all unsolved runes' places; 10,000
draws from the latter as the null, ten plants from the former as the gate.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.rare_place_likelihood
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

DRAWS, LEVEL, PLANTS, GATE, BINS = 10_000, 0.01, 10, 8, 7
RARE = {lp.LATIN.index(r) for r in ("X", "J", "P", "IA", "EA", "OE", "AE")}


def places(words: list[list[int]]) -> list[tuple[int, int, bool]]:
    """Return each rune after the first as (rune, place bin, whether it equals the rune before)."""
    flat = [(r, t) for w in words for t, r in enumerate(w)]
    return [(r, min(t, BINS - 1), r == flat[i][0]) for i, (r, t) in enumerate(flat[1:])]


def main() -> None:
    """Score the doublet places by log-likelihood ratio against draws and ten plants."""
    rng = np.random.default_rng(238)
    segs = [places(words=lp.segments()[i][0]) for i in lp.UNSOLVED]
    every = np.array([b for s in segs for _, b, _ in s])
    dbl = np.array([b for s in segs for _, b, d in s if d])
    rare = np.array([min(t, BINS - 1) for ws in k1.texts().values() for w in ws for t, r in enumerate(w) if r in RARE])
    m0 = np.bincount(every, minlength=BINS) / len(every)
    m1 = (np.bincount(rare, minlength=BINS) + 0.5) / (len(rare) + 0.5 * BINS)
    w = np.log(m1 / m0)
    n = len(dbl)
    null = w[rng.choice(BINS, size=(DRAWS, n), p=m0)].sum(axis=1)
    print(f"python {sys.version.split()[0]}; doublets {n}; rare runes in the texts {len(rare)}")
    print(f"   M0 {np.round(m0, 3).tolist()}\n   M1 {np.round(m1, 3).tolist()}")
    print(f"   doublets' bins {np.bincount(dbl, minlength=BINS).tolist()}")
    found = 0
    for j in range(PLANTS):
        llr = float(w[rng.choice(BINS, size=n, p=m1)].sum())
        p = float((null >= llr).mean())
        found += p < LEVEL
        print(f"   plant {j}: ratio {llr:.2f}, p {p:.4f}")
    real = float(w[dbl].sum())
    p = float((null >= real).mean())
    gate = found >= GATE
    verdict = (
        "void"
        if not gate
        else "supported"
        if p < LEVEL
        else "excluded"
        if real <= float(np.median(null))
        else "undecided"
    )
    print(f"plants found {found} of {PLANTS}, gate {gate}; real ratio {real:.2f} (null median {np.median(null):.2f})")
    print(f"p {p:.4f}; the key-chosen rare-rune zero step is {verdict}")


if __name__ == "__main__":
    main()
