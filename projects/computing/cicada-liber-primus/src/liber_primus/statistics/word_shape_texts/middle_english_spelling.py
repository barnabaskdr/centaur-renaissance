"""Round #479: Middle English as the plaintext. Original-spelling Chaucer, Gower, Langland and a prose treatise spelt
in runes (thorn as TH, yogh as Y) against the unsolved word shape, #314's q̂ and the −4.50 reach of their heads.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.middle_english_spelling
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD
from liber_primus.statistics.sentence_periods.unit_start_word_length import rune_units
from liber_primus.statistics.word_insertion_nulls import binomial_null_lengths as r314
from liber_primus.statistics.word_insertion_nulls.fused_function_words import shape
from liber_primus.statistics.word_shape_texts.early_modern_spelling import HEAD, HEADS, power, spelt
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import interval

TEXTS = {
    "Canterbury Tales": ("pg22120",),
    "Boethius and Troilus": ("pg44833",),
    "Boethius, edited": ("pg42083",),
    "Confessio Amantis": ("pg266",),
    "Piers Plowman": ("pg43660", "pg43661"),
    "Quinte Essence": ("pg17179",),
}
FOLD = str.maketrans(
    {"þ": "th", "Þ": "Th", "ð": "th", "Ð": "Th", "ȝ": "y", "Ȝ": "Y", "æ": "ae", "Æ": "Ae"}  # noqa: RUF001 - yogh
)


def text(names: tuple) -> str:
    """Return the original-spelling texts of the names joined and folded."""
    out = []
    for name in names:
        t = (lp.RAW / "corpora" / "middle" / f"{name}.txt").read_text(encoding="utf-8", errors="ignore")
        t = t[t.index("*** START") : t.rindex("*** END")].split("\n", 1)[1]
        out.append(re.sub(r"[{}]", "", t.translate(FOLD)))
    return "\n".join(out)


def main() -> None:
    """Test Middle English texts against the unsolved word shape, q and the -4.50 reach."""
    rng = np.random.default_rng(479)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    lo, hi = interval(real, n=len(real), rng=rng)
    print(f"low {np.round(lo, 3)}; high {np.round(hi, 3)}", flush=True)
    probs = r314.model(base=r314.words(segs=list(lp.SOLVED_PLAIN)))
    for tag, names in TEXTS.items():
        ln, first, rs = spelt(text(names))
        got = shape(ln, first)
        stream = np.array([r for w in rs for r in w])
        at = rng.integers(0, len(stream) - HEAD, HEADS)
        heads = HELD.score_batch(np.stack([stream[a : a + HEAD] for a in at]))
        print(
            f"{tag}: words {len(ln)}; shape {np.round(got, 3)}; inside {bool(np.all((lo <= got) & (got <= hi)))}; "
            f"q̂ {r314.fit(r314.counts(ln.tolist()), probs)}; heads {heads.mean():.3f}, worst {heads.min():.3f}, "
            f"reach {(heads >= -4.5).mean():.3f}; power {power(ln, first, rng):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
