"""Are long repeats in the unsolved ciphertext (the Discord DJUBEI notes) more common than chance? Counts repeated
words of 5+ runes and repeated rune n-grams (n 5-7, across word breaks) over all unsolved segments, against rune
shuffles within each segment that keep every word length. A key restart or a short key would raise them.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.long_repeats
"""

import sys
from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp

SHUFFLES = 500


def counts(segs_words):
    """Return the repeated 5+ rune word count and repeated rune n-gram counts for n 5 to 7."""
    words = Counter(tuple(w) for ws in segs_words for w in ws if len(w) >= 5)
    rep_words = sum(n - 1 for n in words.values() if n > 1)
    streams = [[r for w in ws for r in w] for ws in segs_words]
    out = [rep_words]
    for n in (5, 6, 7):
        g = Counter(tuple(s[i : i + n]) for s in streams for i in range(len(s) - n + 1))
        out.append(sum(m - 1 for m in g.values() if m > 1))
    return np.array(out)


def main():
    """Compare the long-repeat counts of the unsolved segments with within-segment rune shuffles."""
    segs = lp.segments()
    unsolved = [segs[i][0] for i in lp.UNSOLVED]
    obs = counts(unsolved)
    words = Counter(tuple(w) for ws in unsolved for w in ws if len(w) >= 5)
    print(
        f"python {sys.version.split()[0]}; repeated 5+ rune words: {[(lp.latin(w), n) for w, n in words.items() if n > 1]}"
    )
    rng = np.random.default_rng(seed=3301)
    null = []
    for _ in range(SHUFFLES):
        sh = []
        for ws in unsolved:
            flat = rng.permutation(np.concatenate([np.array(w) for w in ws]))
            sh.append([list(x) for x in np.split(flat, np.cumsum([len(w) for w in ws])[:-1])])
        null.append(counts(sh))
    null = np.array(null)
    for k, label in enumerate(
        ("repeated words of 5+ runes", "repeated 5-grams", "repeated 6-grams", "repeated 7-grams")
    ):
        p = ((null[:, k] >= obs[k]).sum() + 1) / (SHUFFLES + 1)
        print(f"  {label}: observed {obs[k]}, shuffle mean {null[:, k].mean():.2f}, p {p:.4f}")


if __name__ == "__main__":
    sys.exit(main())
