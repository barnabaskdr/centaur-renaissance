"""Roadmap #060: the period-final word shift in Latin, Old English, verse and scripture, which word transpositions
within sentences LP2's flat position profile excludes, and the periods before LP2's opening quotation marks.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.final_word_shift_languages
"""

import sys

import numpy as np
from scipy.stats import binom, kruskal

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods import final_word_shift_power as bi
from liber_primus.statistics.sentence_periods import runs_between_periods as bj

NO_SHIFT = 0.5
ALPHA = 0.01
SAMPLES = 200
SENTENCES = 168
POWER = 0.8
OPENING = (5, 7)


def kinds() -> None:
    """Test the period-final word shift in Latin, Old English, verse and scripture."""
    raw = k1.raw_texts()
    latin = e6.body("pg218.txt")
    beowulf = e6.body("pg9701.txt")
    rows = {
        "Latin (Caesar)": latin[latin.index("GALLIA est") :],
        "Old English (Beowulf)": beowulf[beowulf.index("Hwæt! wē Gār-Dena") : beowulf.index("LIST OF NAMES;")],
        "Blake, Songs": raw["Blake, Songs of Innocence and of Experience"],
        "Yeats, Poems": raw["Yeats, Poems (Gutenberg 38877)"],
        "King James Matthew": raw["Matthew (KJV)"],
    }
    print("BM1 final-word shift by kind of text:")
    for name, text in rows.items():
        fin, oth = bi.english(text=text)
        d, p = float(fin.mean() - oth.mean()), bi.chi(final=fin, other=oth)
        lacks = d < NO_SHIFT or p >= ALPHA
        print(f"   {name}: sentences {len(fin)}; difference {d:+.2f}; p {p:.2g}; lacks the shift {lacks}")


def orders(r: list[int], rng) -> dict[str, list[int]]:
    """Return a sentence's word lengths under each transposition."""
    h = len(r) // 2
    return {
        "reversal": r[::-1],
        "rotation by one": r[1:] + r[:1],
        "rotation by half": r[h:] + r[:h],
        "columnar width 2": r[0::2] + r[1::2],
        "random scramble": list(rng.permutation(r)),
    }


def profile_p(rs: list[list[int]]) -> float:
    """Return the p-value of the word-length profile of sentence runs."""
    bins: list[list[int]] = [[] for _ in bj.NAMES]
    for r in rs:
        bins[0].append(r[0])
        bins[4].append(r[-1])
        mid = r[1:-1]
        for j, x in enumerate(mid):
            bins[1 + 3 * j // len(mid)].append(x)
    return float(kruskal(*bins).pvalue)


def transpositions(rng) -> None:
    """Test which word transpositions within sentences the flat position profile excludes."""
    eng = [r for r in bj.english() if len(r) >= bj.MIN_RUN]
    names = list(orders(eng[0], rng))
    print(f"BM2 Pride and Prejudice sentences of {bj.MIN_RUN}+ words {len(eng)}; {SAMPLES} samples of {SENTENCES}:")
    for name in ["as written", *names]:
        hits = 0
        for _ in range(SAMPLES):
            pick = [eng[i] for i in rng.choice(len(eng), size=SENTENCES, replace=False)]
            rs = pick if name == "as written" else [orders(r, rng)[name] for r in pick]
            hits += profile_p(rs) < ALPHA
        print(f"   {name}: non-flat in {hits / SAMPLES:.2f}; excluded by LP2's flat profile {hits / SAMPLES >= POWER}")


def quotes() -> None:
    """Test the periods before LP2 opening quotation marks against the period share of word joins."""
    joins = sum(len(lp.segments()[i][0]) - 1 for i in lp.UNSOLVED)
    p0 = 168 / joins
    k, n = OPENING
    p = float(binom.sf(k - 1, n, p0))
    print(f"BM3 opening quotes after a period {k} of {n}; period share of word joins {p0:.4f}; p {p:.2g}")
    print(f"   quotation marks behave as punctuation {p < ALPHA}")


def main() -> None:
    """Run the language shifts, the transposition test and the quotation test."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}")
    kinds()
    transpositions(rng=rng)
    quotes()


if __name__ == "__main__":
    main()
