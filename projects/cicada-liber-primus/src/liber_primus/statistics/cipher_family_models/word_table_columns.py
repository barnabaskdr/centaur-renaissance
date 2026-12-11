"""Round #412: a Trithemian word table, each plaintext rune choosing one of 29 words in the column at its word index.
Word lengths then differ by column, which a one-way F over word index mod m shows, with no key and no table.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.word_table_columns
"""

import os
import sys
from collections import Counter

import numpy as np
from scipy.stats import f as f_dist

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods.unit_start_word_length import rune_units
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import ENGLISH, tokens

MS, SHUFFLES, PLANTS = range(2, 61), 1000, 10


def spread(n: np.ndarray, starts: np.ndarray) -> float:
    """Largest -log10 F-test p over m for word lengths n, the word index restarting at each of the given starts."""
    idx = np.arange(len(n)) - starts
    total, top = ((n - n.mean()) ** 2).sum(), 0.0
    for m in MS:
        k = idx % m
        size = np.bincount(k, minlength=m).astype(float)
        means = np.bincount(k, weights=n, minlength=m) / size
        between = (size * (means - n.mean()) ** 2).sum()
        fv = (between / (m - 1)) / ((total - between) / (len(n) - m))
        top = max(top, -float(f_dist.logsf(fv, m - 1, len(n) - m)) / np.log(10))
    return top


def plant(common: list[int], plain: list[int], m: int, rng: np.random.Generator) -> np.ndarray:
    """Encode plain through a planted word table of m columns drawn from common word lengths."""
    table = rng.choice(common, (m, lp.N))
    return table[np.arange(len(plain)) % m, np.array(plain)]


def null(n: np.ndarray, starts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return the spread statistic over SHUFFLES permutations of the word lengths n."""
    return np.array([spread(rng.permutation(n), starts) for _ in range(SHUFFLES)])


def main() -> None:
    """Run planted controls per column count m, then score the real word lengths against shuffles."""
    rng = np.random.default_rng(412)
    counts: Counter = Counter()
    for name in ENGLISH:
        counts.update(tokens((lp.RAW / "gutenberg" / f"{name}.txt").read_text(encoding="utf-8", errors="ignore"))[0])
    common = [len(runes(w)) for w, _ in counts.most_common(5000)]
    plain = [r for seg in lp.plain_segments() for w in seg for r in w]
    segs = [[n for u in rune_units(i=i) for n in u] for i in lp.UNSOLVED]
    print(f"python {sys.version.split()[0]}; words {sum(map(len, segs))}; plain {len(plain)}", flush=True)
    for m in (5, 13, 29, 60):
        zero = np.zeros(len(plain), dtype=np.int64)
        limit = null(plant(common, plain, m, rng), zero, rng).max()
        runs = [spread(plant(common, plain, m, rng), zero) for _ in range(PLANTS)]
        print(f"controls m {m}: score {sorted(round(float(r), 2) for r in runs)}; null max {limit:.2f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    n = np.array([x for s in segs for x in s], dtype=float)
    forms = {
        "whole text": np.zeros(len(n), dtype=np.int64),
        "per segment": np.concatenate(
            [np.full(len(s), a) for s, a in zip(segs, np.cumsum([0, *map(len, segs[:-1])]), strict=True)]
        ),
    }
    for name, starts in forms.items():
        v, ns = spread(n, starts), null(n, starts, rng)
        print(f"{name}: max score {v:.3f}; null max {ns.max():.3f}; p {(ns >= v).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
