"""Roadmap #056: the power of #055.1's final-word test, the final-word shift in punctuated English, where LP2's periods
fall against line and page ends, and the word before LP2's other marks.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.final_word_shift_power
"""

import re
import sys

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods import doublets_at_sentence_ends as be
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh

SETS = 1_000
POWER = 0.8
ALPHA = 0.01
OUTSIDE = ("Emerson, Self-Reliance", "Guest, Mabinogion", "Mumonkan (Senzaki and Reps)", "Crowley, Liber AL")
GENERAL = 4
MARKS = ('"', "&", ";", "'")
MIN_MARKS = 5


def chi(final: np.ndarray, other: np.ndarray) -> float:
    """Return #055.1's chi-square p for two arrays of word lengths, binned 1-6 and 7+."""
    table = np.array([[np.sum(np.minimum(x, bh.TOP) == k) for k in range(1, bh.TOP + 1)] for x in (final, other)])
    return float(chi2_contingency(table[:, table.sum(axis=0) > 0]).pvalue)


def power(lp1: list[tuple[list[int], bool, bool]], rng) -> None:
    """Print the power of the final-word test on LP1 under full and half shifts."""
    fin = np.array([len(w) for w, _, e in lp1 if e])
    oth = np.array([len(w) for w, _, e in lp1 if not e])
    print(f"BI1 LP1 finals {len(fin)}, others {len(oth)}; {SETS} sets of 168 and 2,760")
    for label, mix in (("full shift", 1.0), ("half shift", 0.5)):
        hits = 0
        for _ in range(SETS):
            f = np.where(rng.random(168) < mix, rng.choice(fin, size=168), rng.choice(oth, size=168))
            hits += chi(final=f, other=rng.choice(oth, size=2760)) < ALPHA
        print(f"   {label}: power {hits / SETS:.3f}")


def english(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Return final and other word lengths of punctuated English sentences."""
    fin, oth = [], []
    for s in re.split(r"[.!?]", text):
        ws = e6.words(text=s)
        ws = [w for w in ws if w]
        if ws:
            fin.append(len(ws[-1]))
            oth += [len(w) for w in ws[:-1]]
    return np.array(fin), np.array(oth)


def shift(texts: list[str]) -> None:
    """Print the final-word shift in punctuated prose."""
    raw = k1.raw_texts()
    rows = {"Pride and Prejudice": e6.body("pg1342.txt"), **{k: raw[k] for k in OUTSIDE}}
    print("BI2 final-word shift (runes) in punctuated prose:")
    general = 0
    for name, text in rows.items():
        fin, oth = english(text=text)
        p, diff = chi(final=fin, other=oth), float(fin.mean() - oth.mean())
        general += diff > 0 and p < ALPHA
        print(f"   {name}: sentences {len(fin)}; difference {diff:+.2f}; p {p:.2g}")
    for name, segs in (("LP1 koan story", (bh.KOAN,)), ("3301's LP1 prose", [i for i in bh.LP1 if i != bh.KOAN])):
        rs = [r for i in segs for r in bh.words(seg=texts[i])]
        fin = np.array([len(w) for w, _, e in rs if e])
        oth = np.array([len(w) for w, _, e in rs if not e])
        p = chi(final=fin, other=oth)
        print(f"   {name}: finals {len(fin)}; difference {fin.mean() - oth.mean():+.2f}; p {p:.2g}")
    print(
        f"   outside texts with a positive shift at p < {ALPHA}: {general} of {len(rows)}; general {general >= GENERAL}"
    )


def placement(texts: list[str]) -> None:
    """Test where LP2 periods fall against line ends and page ends."""
    for name, segs in (("LP2", lp.UNSOLVED), ("LP1", bh.LP1)):
        runs = np.array([n for i in segs for n in bh.sentences(seg=texts[i])])
        print(f"BI3a {name} words between periods: {len(runs)} runs; CV {runs.std() / runs.mean():.2f} (geometric 1.0)")
    for label, end in (("line", "/"), ("page", "%")):
        dot = [0, 0]
        sep = [0, 0]
        for i in lp.UNSOLVED:
            s = re.sub(r"\s", "", texts[i])
            for j, c in enumerate(s[:-1]):
                if c in "-.":
                    tally = dot if c == "." else sep
                    tally[0] += s[j + 1] == end or (end == "%" and s[j + 1 : j + 3] == "/%")
                    tally[1] += 1
        p = float(fisher_exact([[dot[0], dot[1] - dot[0]], [sep[0], sep[1] - sep[0]]], alternative="greater").pvalue)
        print(
            f"BI3 periods followed by a {label} end {dot[0]}/{dot[1]} ({dot[0] / dot[1]:.3f}); word separators "
            f"{sep[0]}/{sep[1]} ({sep[0] / sep[1]:.3f}); p {p:.4f}; tied to layout {p < ALPHA}"
        )


def marks(texts: list[str]) -> None:
    """Print the word before each other mark in LP2."""
    print("BI4 the word before other marks in LP2:")
    for m in MARKS:
        before, other = [], []
        for i in lp.UNSOLVED:
            for tok_words, after in _split(seg=texts[i], mark=m):
                (before if after else other).append(len(tok_words))
        if len(before) < MIN_MARKS:
            print(f"   {m!r}: {len(before)} occurrences, below {MIN_MARKS}")
            continue
        print(f"   {m!r}: {len(before)}; difference {np.mean(before) - np.mean(other):+.2f}")


def _split(seg: str, *, mark: str) -> list[tuple[list[int], bool]]:
    out: list[tuple[list[int], bool]] = []
    for tok in re.split(r"([-.&%§,;:\"']+)", seg.replace("/", "")):
        w = [lp.IDX[c] for c in tok if c in lp.IDX]
        if w:
            out.append((w, False))
        elif mark in tok and out:
            out[-1] = (out[-1][0], True)
    return out


def main() -> None:
    """Run the power, shift, placement and mark tests."""
    rng = np.random.default_rng(3301)
    texts = be.texts()
    lp1 = [r for i in bh.LP1 for r in bh.words(seg=texts[i])]
    print(f"python {sys.version.split()[0]}; sets {SETS}")
    power(lp1=lp1, rng=rng)
    shift(texts=texts)
    placement(texts=texts)
    marks(texts=texts)


if __name__ == "__main__":
    main()
