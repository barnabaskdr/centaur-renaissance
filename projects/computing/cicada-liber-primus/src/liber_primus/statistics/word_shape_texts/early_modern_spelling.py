"""Round #478: Early Modern spelling as the plaintext. Original-spelling texts spelt in runes against the unsolved word
shape (#393's three statistics), #314's q̂, and the −4.50 reach of their heads under the solved trigram model.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.early_modern_spelling
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD
from liber_primus.statistics.sentence_periods.unit_start_word_length import rune_units
from liber_primus.statistics.word_insertion_nulls import binomial_null_lengths as r314
from liber_primus.statistics.word_insertion_nulls.fused_function_words import shape
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, WORDS, interval, tokens

TEXTS = {"First Folio": "pg2270", "Faerie Queene": "pg6930", "Hakluyt": "pg7182", "Maundeville": "pg54281"}
WHERE = {"pg54281": "middle"}
HEADS, HEAD, WINS = 300, 200, 40
MERGED = {lp.LATIN.index(x) for x in ("TH", "EO", "NG", "OE", "AE", "IA", "EA")}


def text(name: str) -> str:
    """Return an original-spelling text without its header and markup lines."""
    t = (lp.RAW / "corpora" / WHERE.get(name, "early") / f"{name}.txt").read_text(encoding="utf-8", errors="ignore")
    t = t[t.index("*** START") : t.rindex("*** END")].split("\n", 1)[1]
    return "\n".join(ln for ln in t.split("\n") if ">" not in ln)


def spelt(raw: str) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Return the lengths, first-word flags and runes of the words of a text."""
    ws, first = tokens(raw)
    rs = [runes(w) for w in ws]
    keep = [i for i, r in enumerate(rs) if r]
    return np.array([len(rs[i]) for i in keep]), np.array([first[i] for i in keep]), [rs[i] for i in keep]


def units(ln: np.ndarray, first: np.ndarray) -> list[list[int]]:
    """Return the word lengths of each punctuation unit."""
    return [u.tolist() for u in np.split(ln, np.flatnonzero(first)[1:]) if len(u)]


def power(ln: np.ndarray, first: np.ndarray, rng: np.random.Generator) -> float:
    """Share of stretches of the unsolved word count whose own interval holds the whole text's statistics."""
    whole, opens, hit = shape(ln, first), np.flatnonzero(first), 0
    for at in rng.choice(opens[opens < len(ln) - WORDS], WINS):
        lo, hi = interval(units(ln[at : at + WORDS], first[at : at + WORDS]), n=500, rng=rng)
        hit += bool(np.all((lo <= whole) & (whole <= hi)))
    return hit / WINS


def main() -> None:
    """Test Early Modern texts against the unsolved word shape, q and the -4.50 reach."""
    rng = np.random.default_rng(478)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    lo, hi = interval(real, n=len(real), rng=rng)
    print(f"python {sys.version.split()[0]}; low {np.round(lo, 3)}; high {np.round(hi, 3)}", flush=True)
    base = r314.words(segs=list(lp.SOLVED_PLAIN))
    probs = r314.model(base=base)
    print(f"unsolved q̂ {r314.fit(r314.counts(r314.words(segs=list(lp.UNSOLVED))), probs)}", flush=True)
    refs = {n: (lp.RAW / "gutenberg" / f"{n}.txt").read_text(encoding="utf-8", errors="ignore") for n in PROSE}
    for tag, raw in {**{f"modern {n}": t for n, t in refs.items()}, **{n: text(f) for n, f in TEXTS.items()}}.items():
        ln, first, rs = spelt(raw)
        got = shape(ln, first)
        stream = np.array([r for w in rs for r in w])
        at = rng.integers(0, len(stream) - HEAD, HEADS)
        heads = HELD.score_batch(np.stack([stream[a : a + HEAD] for a in at]))
        print(
            f"{tag}: words {len(ln)}; shape {np.round(got, 3)}; inside {bool(np.all((lo <= got) & (got <= hi)))}; "
            f"q̂ {r314.fit(r314.counts(ln.tolist()), probs)}; heads {heads.mean():.3f}, worst {heads.min():.3f}, "
            f"reach {(heads >= -4.5).mean():.3f}; merged share {np.isin(stream, list(MERGED)).mean():.3f}; "
            f"power {power(ln, first, rng):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
