"""Roadmap #070.3: whether one preparation step, removing English function words, gives Pride and Prejudice LP2's
final-word shift, short-word neighbours, two-rune share, lag-1 and run lengths together.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.function_word_removal
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.word_length_english import neighbour_word_lengths as bp

SAMPLES = 200
SENTENCES = 168
NAMES = ("final-word shift", "after a short word", "two-rune share", "lag-1", "median run")
# Closed classes: articles, pronouns, prepositions, conjunctions, auxiliaries and modals.
FUNCTION = frozenset(
    [
        "A",
        "AN",
        "THE",
        "I",
        "ME",
        "MY",
        "MINE",
        "WE",
        "US",
        "OUR",
        "OURS",
        "YOU",
        "YOUR",
        "YOURS",
        "HE",
        "HIM",
        "HIS",
        "SHE",
        "HER",
        "HERS",
        "IT",
        "ITS",
        "THEY",
        "THEM",
        "THEIR",
        "THEIRS",
        "THIS",
        "THAT",
        "THESE",
        "THOSE",
        "WHO",
        "WHOM",
        "WHOSE",
        "WHICH",
        "WHAT",
        "MYSELF",
        "HIMSELF",
        "HERSELF",
        "ITSELF",
        "THEMSELVES",
        "YOURSELF",
        "OURSELVES",
        "OF",
        "TO",
        "IN",
        "ON",
        "AT",
        "BY",
        "FOR",
        "WITH",
        "FROM",
        "INTO",
        "UPON",
        "ABOUT",
        "AGAINST",
        "BETWEEN",
        "THROUGH",
        "DURING",
        "BEFORE",
        "AFTER",
        "ABOVE",
        "BELOW",
        "UNDER",
        "OVER",
        "WITHOUT",
        "WITHIN",
        "AMONG",
        "TOWARDS",
        "AND",
        "OR",
        "BUT",
        "NOR",
        "SO",
        "YET",
        "IF",
        "THAN",
        "AS",
        "BECAUSE",
        "THOUGH",
        "ALTHOUGH",
        "WHILE",
        "WHETHER",
        "BE",
        "AM",
        "IS",
        "ARE",
        "WAS",
        "WERE",
        "BEEN",
        "BEING",
        "HAVE",
        "HAS",
        "HAD",
        "HAVING",
        "DO",
        "DOES",
        "DID",
        "SHALL",
        "SHOULD",
        "WILL",
        "WOULD",
        "MAY",
        "MIGHT",
        "MUST",
        "CAN",
        "COULD",
        "NOT",
    ]
)


def sentences(strip: bool) -> list[list[int]]:
    """Return Pride and Prejudice's sentences as rune word lengths, optionally without function words."""
    out = []
    for s in re.split(r"[.!?]", e6.body("pg1342.txt")):
        toks = [t for t in re.findall(r"[A-Za-z]+", s) if not (strip and t.upper() in FUNCTION)]
        ws = [len(w) for w in e6.words(text=" ".join(toks)) if w]
        if ws:
            out.append(ws)
    return out


def stats(runs: list[list[int]]) -> np.ndarray:
    """Return the five word-layer statistics of a set of runs."""
    fin = np.array([r[-1] for r in runs], float)
    oth = np.array([w for r in runs for w in r[:-1]], float)
    flat = np.array([w for r in runs for w in r], float)
    return np.array(
        [
            fin.mean() - oth.mean(),
            bp.after_short(runs)[0],
            float(np.mean(flat == 2)),
            bj.lag1(flat),
            float(np.median([len(r) for r in runs])),
        ]
    )


def main() -> None:
    """Compare LP2 with Pride and Prejudice samples after function-word removal."""
    rng = np.random.default_rng(3301)
    real = stats(bj.runs(segs=lp.UNSOLVED))
    names = NAMES
    print(f"python {sys.version.split()[0]}; samples {SAMPLES} of {SENTENCES}; function words {len(FUNCTION)}")
    print("   LP2: " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(names, real, strict=True)))
    for label, strip in (("P&P as written (control)", False), ("P&P without function words", True)):
        eng = sentences(strip=strip)
        sims = np.array(
            [stats([eng[i] for i in rng.choice(len(eng), size=SENTENCES, replace=False)]) for _ in range(SAMPLES)]
        )
        lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
        ok = (lo <= real) & (real <= hi)
        print(f"BW3 {label}: sentences {len(eng)}")
        for n, v, a, b, k in zip(names, real, lo, hi, ok, strict=True):
            print(f"   {n}: LP2 {v:+.3f} in [{a:+.3f}, {b:+.3f}] {bool(k)}")
        print(f"   explains LP2's word layer {bool(ok.all())}")


if __name__ == "__main__":
    main()
