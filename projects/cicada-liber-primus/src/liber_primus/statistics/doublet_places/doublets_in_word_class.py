"""Round #488: if the skip rule were lifted for whole words of a class, doublets would crowd into those words. S counts
pairs of doublets charged to one word, a junction pair going to the later word, against flat placement on all pairs.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.doublets_in_word_class
"""

import os

import numpy as np

from liber_primus.core import gematria as lp

DRAWS, PLANTS, SHARES = 20_000, 2_000, (0.19, 0.262, 0.3, 0.5)


def layout() -> tuple[np.ndarray, np.ndarray]:
    """Word number of every checked pair within a segment, and whether that pair is a doublet."""
    owner, dbl, w = [], [], 0
    for i in lp.UNSOLVED:
        last = None
        for word in lp.segments()[i][0]:
            for r in word:
                if last is not None:
                    owner.append(w)
                    dbl.append(r == last)
                last = r
            w += 1
    return np.array(owner), np.array(dbl)


def stat(hits: np.ndarray, n: int) -> int:
    """Return the number of doublet pairs charged to the same word."""
    m = np.bincount(hits, minlength=n)
    return int((m * (m - 1) // 2).sum())


def main() -> None:
    """Compare same-word doublet pairs with flat placement over all pairs."""
    owner, dbl = layout()
    n, pairs, d = int(owner.max()) + 1, len(owner), int(dbl.sum())
    print(f"pairs {pairs}; words with a pair {len(np.unique(owner))}; doublets {d}", flush=True)
    rng = np.random.default_rng(488)
    null = np.sort([stat(owner[rng.choice(pairs, d, replace=False)], n) for _ in range(DRAWS)])
    line = int(null[int(0.95 * DRAWS)])
    print(f"flat S mean {null.mean():.2f}, 95th percentile {line}, max {null[-1]}", flush=True)
    for f in SHARES:
        rate, hit = d / pairs / f, 0
        for _ in range(PLANTS):
            on = rng.random(n) < f
            hits = owner[on[owner] & (rng.random(pairs) < rate)]
            hit += stat(hits, n) > line
        print(f"plant class share {f}, rate in class {rate:.4f}: power {hit / PLANTS:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    real = stat(owner[dbl], n)
    print(f"#488 real S {real}, line {line}, one-sided p {(null >= real).mean():.4f}", flush=True)
    m = np.bincount(owner[dbl], minlength=n)
    print("words by doublets held:", dict(enumerate(np.bincount(m).tolist())), flush=True)


if __name__ == "__main__":
    main()
