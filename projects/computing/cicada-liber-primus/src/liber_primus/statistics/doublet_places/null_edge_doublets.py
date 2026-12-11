"""Round #508: where nulls sit decides how many ways each adjacent pair has to hold one, so the doublets' places test a
null law with no key. Pairs: across a word break, a word's first, last or only pair, or mid-word.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.null_edge_doublets
"""

import os
import sys

import numpy as np
from scipy.stats import binom, chisquare

from liber_primus.core import gematria as lp

CLASSES = ("cross", "first", "last", "only", "mid")
# Ways a pair can hold one null: a null after each rune never opens a word, one before each never closes it.
FORMS = {
    "after each rune": (1, 1, 2, 1, 2),
    "before each rune": (1, 2, 1, 1, 2),
    "strictly inside a word": (0, 1, 1, 0, 2),
    "any gap, word ends too": (2, 2, 2, 2, 2),
}
TOTAL = 86


def table() -> tuple[np.ndarray, np.ndarray]:
    """Pair and doublet counts per class, unsolved segments, pairs inside each segment only."""
    pairs, dbl = np.zeros(5, np.int64), np.zeros(5, np.int64)
    segs = lp.segments()
    for i in lp.UNSOLVED:
        words = [w for w in segs[i][0] if w]
        for n, w in enumerate(words):
            for j in range(len(w) - 1):
                cl = 3 if len(w) == 2 else 1 if j == 0 else 2 if j == len(w) - 2 else 4
                pairs[cl] += 1
                dbl[cl] += w[j] == w[j + 1]
            if n + 1 < len(words):
                pairs[0] += 1
                dbl[0] += w[-1] == words[n + 1][0]
    return pairs, dbl


def main() -> None:
    """Compare doublet counts by pair class with each null-law form and print the fits."""
    pairs, dbl = table()
    flat = pairs / pairs.sum()
    print(f"pairs {dict(zip(CLASSES, pairs.tolist(), strict=True))}, total {pairs.sum()}", flush=True)
    print(f"flat expected of 86 {np.round(86 * flat, 1)}", flush=True)
    for name, ways in FORMS.items():
        w = pairs * np.array(ways, float)
        p = w / w.sum()
        low = np.array(ways) < max(ways)
        share, base = float(p[low].sum()), float(flat[low].sum())
        line = int(binom.ppf(0.99, TOTAL, share)) if share else 0
        print(
            f"{name}: expected {np.round(86 * p, 1)}, few-way share {share:.3f}, flat {base:.3f}, line {line}, "
            f"power against flat {binom.sf(line, TOTAL, base):.3f}",
            flush=True,
        )
        if not os.environ.get("CONTROLS_ONLY"):
            got = int(dbl[low].sum())
            print(f"#508 {name}: few-way doublets {got}, p {binom.sf(got - 1, TOTAL, share):.2e}", flush=True)
    if not os.environ.get("CONTROLS_ONLY"):
        print(
            f"#508 real {dict(zip(CLASSES, dbl.tolist(), strict=True))}, rates {np.round(dbl / pairs, 4)}", flush=True
        )
        print(f"#508 flat chi-square p {chisquare(dbl, 86 * flat).pvalue:.3f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
