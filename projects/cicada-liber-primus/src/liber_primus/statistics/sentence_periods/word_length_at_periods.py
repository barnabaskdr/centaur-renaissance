"""Roadmap #055: whether word lengths shift beside LP2's periods as they do beside LP1's, and LP2's sentence lengths in
words against 3301's own solved prose and the borrowed koan story.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.word_length_at_periods
"""

import re
import sys

import numpy as np
from scipy.stats import chi2_contingency, ks_2samp

from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods import doublets_at_sentence_ends as be

LP1 = (0, 1, 2, 3, 4, 5, 6, 16, 17)
KOAN = 3
TOP = 7
ALPHA = 0.01


def words(seg: str) -> list[tuple[list[int], bool, bool]]:
    """Return each word with whether a period precedes it and whether one follows it."""
    out, before = [], False
    for tok in re.split(r"([-.&%§,;:\"]+)", seg.replace("/", "")):
        w = [lp.IDX[c] for c in tok if c in lp.IDX]
        if w:
            out.append([w, before, False])
            before = False
        elif "." in tok:
            before = True
            if out:
                out[-1][2] = True
    return [(w, a, b) for w, a, b in out]


def sentences(seg: str) -> list[int]:
    """Return the number of words in each period-bounded sentence; a trailing unterminated run is dropped."""
    out, n = [], 0
    for _, _, end in words(seg=seg):
        n += 1
        if end:
            out.append(n)
            n = 0
    return out


def contrast(label: str, *, rows: list[tuple[list[int], bool, bool]]) -> dict[str, tuple[float, float]]:
    """Return the opener and final word-length contrasts of word rows."""
    size = np.minimum([len(w) for w, _, _ in rows], TOP)
    out = {}
    for name, j in (("openers", 1), ("finals", 2)):
        f = np.array([r[j] for r in rows])
        table = [[int(np.sum((size == k) & f)) for k in range(1, TOP + 1)]]
        table.append([int(np.sum((size == k) & ~f)) for k in range(1, TOP + 1)])
        p = float(chi2_contingency(np.array(table)[:, np.array(table).sum(axis=0) > 0]).pvalue)
        diff = float(size[f].mean() - size[~f].mean())
        out[name] = (p, diff)
        print(f"   {label} {name}: {f.sum()} against {(~f).sum()}; mean length difference {diff:+.2f}; p {p:.2g}")
    return out


def main() -> None:
    """Compare word lengths beside LP2 and LP1 periods and the sentence lengths."""
    texts = be.texts()
    lp2 = [r for i in lp.UNSOLVED for r in words(seg=texts[i])]
    lp1 = [r for i in LP1 for r in words(seg=texts[i])]
    print(f"python {sys.version.split()[0]}; LP2 words {len(lp2)}; LP1 words {len(lp1)}")
    print("BH1 word lengths beside periods (bins 1-6, 7+):")
    one, two = contrast(label="LP1", rows=lp1), contrast(label="LP2", rows=lp2)
    real = [n for n in two if two[n][0] < ALPHA and np.sign(two[n][1]) == np.sign(one[n][1])]
    print(f"   LP2's periods real punctuation {bool(real)} ({', '.join(real) or 'neither'})")
    groups = {
        "LP2": [n for i in lp.UNSOLVED for n in sentences(seg=texts[i])],
        "3301's LP1": [n for i in LP1 if i != KOAN for n in sentences(seg=texts[i])],
        "koan story": sentences(seg=texts[KOAN]),
    }
    print("BH2 words per sentence:")
    for name, v in groups.items():
        line = f"   {name}: {len(v)} sentences; median {np.median(v):.0f}, mean {np.mean(v):.1f}"
        if name != "LP2":
            line += f"; KS p against LP2 {ks_2samp(groups['LP2'], v).pvalue:.4f}"
        print(line)


if __name__ == "__main__":
    main()
