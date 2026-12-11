"""Roadmap #067: which local text LP2's word-length distribution is nearest, LP2's two-rune share against the spread
across English texts, and which texts' sentence lengths match LP2's runs between periods.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.nearest_text_lengths
"""

import re
import sys

import numpy as np
from scipy.stats import ks_2samp

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.word_length_english import function_word_signatures as bo
from liber_primus.statistics.word_length_english import neighbour_word_lengths as bp
from liber_primus.statistics.word_length_english import short_word_references as bq

SAMPLES = 200
FITS = 0.05
MIN_SENTENCES = 100
NOT_ENGLISH = ("Caesar (Latin)", "Beowulf (Old English)")


def texts() -> dict[str, str]:
    """Return the local texts by name."""
    latin = e6.body("pg218.txt")
    beowulf = e6.body("pg9701.txt")
    return {
        **k1.raw_texts(),
        "Pride and Prejudice": e6.body("pg1342.txt"),
        "Caesar (Latin)": latin[latin.index("GALLIA est") :],
        "Beowulf (Old English)": beowulf[beowulf.index("Hwæt! wē Gār-Dena") : beowulf.index("LIST OF NAMES;")],
    }


def score(x: np.ndarray, ref: np.ndarray, rng) -> tuple[float, bool]:
    """Return LP2's chi/df over the reference's 95th percentile, and whether the null used contiguous blocks."""
    dist = bp.counts(ref)
    blocks = len(ref) >= 2 * len(x)
    if blocks:
        starts = rng.integers(0, len(ref) - len(x), size=SAMPLES)
        null = [bq.chi_df(ref[s : s + len(x)], dist=dist) for s in starts]
    else:
        null = [bq.chi_df(rng.choice(ref, size=len(x)), dist=dist) for _ in range(SAMPLES)]
    return bq.chi_df(x, dist=dist) / float(np.percentile(null, 95)), blocks


def nearest(x, *, lengths, rng) -> None:
    """Rank the texts by how well their word lengths fit LP2."""
    own, msgs = bo.english_3301()
    rows = {**lengths, "3301's pooled English": np.array(own + msgs)}
    scored = {name: score(x, ref, rng) for name, ref in rows.items()}
    print("BT1 texts ranked by LP2's chi/df over their 95th percentile (1 or below fits; * resampled null):")
    for name, (s, blocks) in sorted(scored.items(), key=lambda kv: kv[1][0]):
        print(f"   {s:6.2f} {'' if blocks else '*'} {name} ({len(rows[name])} words)")


def share(x) -> float:
    """Return the two-rune share of word lengths."""
    return float(np.mean(np.asarray(x) == 2))


def two_rune(x, *, lengths) -> None:
    """Print the LP2 two-rune share against the spread across English texts."""
    eng = {n: share(v) for n, v in lengths.items() if n not in NOT_ENGLISH}
    lo, hi = min(eng.values()), max(eng.values())
    own, msgs = bo.english_3301()
    mid = float(np.median(list(eng.values())))
    print(f"BT2 two-rune share across {len(eng)} English texts: {lo:.3f} to {hi:.3f}, median {mid:.3f}")
    for name in (min(eng, key=lambda n: eng[n]), max(eng, key=lambda n: eng[n]), "Pride and Prejudice"):
        print(f"   {name}: {eng[name]:.3f}")
    for name, v in (("LP2", x), ("LP1 own prose", own), ("3301's signed messages", msgs)):
        print(f"   {name}: {share(v):.3f}; below {np.mean(np.array(list(eng.values())) < share(v)):.2f} of the texts")
    print(f"   LP2 unusual for English {not lo <= share(x) <= hi}")


def sentence_lengths(lp2, *, raw) -> None:
    """Compare LP2 runs with each text sentence lengths by KS."""
    n2 = [len(r) for r in lp2]
    matches, rows = [], 0
    print(f"BT3 LP2 runs against each text's sentences ({MIN_SENTENCES}+ sentences), KS:")
    for name, text in raw.items():
        ns = [k for k in (len([w for w in e6.words(text=s) if w]) for s in re.split(r"[.!?]", text)) if k]
        if len(ns) < MIN_SENTENCES:
            continue
        rows += 1
        p = float(ks_2samp(n2, ns).pvalue)
        matches += [name] if p >= FITS else []
        print(f"   {name}: sentences {len(ns)}, median {np.median(ns):.0f}; p {p:.2g}")
    print(f"   texts tested {rows}; matching {matches or 'none'}")


def main() -> None:
    """Run the nearest-text, two-rune and sentence-length tests."""
    rng = np.random.default_rng(3301)
    lp2 = bj.runs(segs=lp.UNSOLVED)
    x = np.array([w for r in lp2 for w in r])
    raw = texts()
    lengths = {n: np.array([len(w) for w in e6.words(text=t) if w]) for n, t in raw.items()}
    print(f"python {sys.version.split()[0]}; samples {SAMPLES}; texts {len(raw)}")
    nearest(x=x, lengths=lengths, rng=rng)
    two_rune(x=x, lengths=lengths)
    sentence_lengths(lp2=lp2, raw=raw)


if __name__ == "__main__":
    main()
