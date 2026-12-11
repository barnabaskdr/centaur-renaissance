"""Roadmap #002.1: do solved-vocabulary words appear unenciphered in the unsolved pages more often than chance? Exact
word matches (separators from iddqd) for words of 3+ runes, against rune shuffles within each unsolved segment that
keep word lengths. Also locates the CIRCUMFERENCE(S) words.
Usage: lab.py run cicada-liber-primus liber_primus.plaintext.cleartext_words
"""

import numpy as np

from liber_primus.core import gematria as lp

SHUFFLES = 2000
MIN_LEN = (3, 4, 5, 6)


def main():
    """Count solved-vocabulary matches in unsolved segments against shuffles; locate CIRCUM- words."""
    segs = lp.segments()
    vocab = {tuple(w) for ws in lp.plain_segments() for w in ws}
    target = lp.IDX["ᚳ"], lp.IDX["ᛁ"], lp.IDX["ᚱ"], lp.IDX["ᚳ"], lp.IDX["ᚢ"], lp.IDX["ᛗ"]  # noqa: RUF001 - runes
    hits = [(i, lp.latin(w)) for i, (ws, _) in enumerate(segs) for w in ws if tuple(w[:6]) == target]
    print(f"CIRCUM- words in the transcription: {hits}; unsolved segments are {lp.UNSOLVED}")
    print(f"solved vocabulary: {len(vocab)} distinct words")

    rng = np.random.default_rng(seed=3301)
    unsolved = [segs[i][0] for i in lp.UNSOLVED]
    for m in MIN_LEN:
        voc = {w for w in vocab if len(w) >= m}
        obs = [lp.latin(w) for ws in unsolved for w in ws if tuple(w) in voc]
        null = []
        for _ in range(SHUFFLES):
            n = 0
            for ws in unsolved:
                flat = rng.permutation(np.concatenate([np.array(w) for w in ws]))
                cut = np.cumsum([len(w) for w in ws])[:-1]
                n += sum(tuple(int(x) for x in w) in voc for w in np.split(flat, cut) if len(w) >= m)
            null.append(n)
        null = np.array(null)
        print(
            f"  words of {m}+ runes: observed {len(obs)} {sorted(set(obs))[:12]}; shuffle mean {null.mean():.2f}, "
            f"p {((null >= len(obs)).sum() + 1) / (SHUFFLES + 1):.4f}"
        )


if __name__ == "__main__":
    main()
