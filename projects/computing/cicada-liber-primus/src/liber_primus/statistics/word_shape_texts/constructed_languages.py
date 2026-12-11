"""Round #480: a constructed language as the plaintext. Esperanto, Interlingua, Lojban and Toki Pona in runes, each
corpus against the unsolved word shape and the -4.50 reach. Stretches of the unsolved word count ask if a language
can make that shape at all.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_shape_texts.constructed_languages
"""

import bz2
import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD
from liber_primus.statistics.sentence_periods.unit_start_word_length import rune_units
from liber_primus.statistics.word_insertion_nulls.fused_function_words import shape
from liber_primus.statistics.word_shape_texts.early_modern_spelling import HEAD, HEADS, spelt
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, WORDS, interval

CORPORA = lp.RAW / "corpora"
STRETCHES = 200
FOLD = str.maketrans("ĉĝĥĵŝŭĈĜĤĴŜŬ", "cghjsuCGHJSU")
GUT = {
    "Esperanto, Gutenberg": ("esperanto", (8224, 11307, 11511, 17482, 17945, 20006, 24145, 24525)),
    "Interlingua, Gutenberg": ("interlingua", (15949,)),
}
TATOEBA = {
    "Esperanto, Tatoeba": "esperanto/epo_tatoeba.tsv.bz2",
    "Interlingua, Tatoeba": "interlingua/ina_tatoeba.tsv.bz2",
    "Lojban, Tatoeba": "lojban/jbo_tatoeba.tsv.bz2",
    "Toki Pona, Tatoeba": "tokipona/tok_tatoeba.tsv.bz2",
}
WIKI = {"Interlingua, Wikipedia": "interlingua/iawiki.xml.bz2", "Lojban, Wikipedia": "lojban/jbowiki.xml.bz2"}


def gutenberg(group: str, ids: tuple) -> str:
    """Return the Gutenberg texts of a group joined without their headers."""
    out = []
    for n in ids:
        t = (CORPORA / group / f"pg{n}.txt").read_text(encoding="utf-8", errors="ignore")
        out.append(t[t.index("*** START") : t.rindex("*** END")].split("\n", 1)[1])
    return "\n".join(out)


def tatoeba(name: str) -> str:
    """Return the Tatoeba sentences of a corpus file."""
    with bz2.open(CORPORA / name, "rt", encoding="utf-8") as lines:
        return "\n".join(ln.rstrip("\n").split("\t")[2].rstrip(" .!?") + "." for ln in lines if ln.count("\t") >= 2)


def wiki(name: str) -> str:
    """Return the long lines of a Wikipedia dump file."""
    with bz2.open(CORPORA / name, "rt", encoding="utf-8") as fh:
        raw = fh.read()
    out = []
    for body in re.findall(r"<text[^>]*>(.*?)</text>", raw, flags=re.S):
        t = re.sub(r"\{\{.*?\}\}|\[\[[^\]|]*\||\[\[|\]\]|&lt;.*?&gt;|&[a-z]+;|'''?|==+", " ", body, flags=re.S)
        out += [ln for ln in t.split("\n") if len(ln) > 80 and not ln.startswith(("*", "|", "{", "!", "#"))]
    return "\n".join(out)


def clean(t: str) -> str:
    """Return the text with folded letters and no apostrophes."""
    return re.sub(r"(?<=\s)\.", " ", t.translate(FOLD)).replace("'", "")


def stretches(ln: np.ndarray, *, first: np.ndarray, lo, hi, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    """Return the in-interval share and shape of stretches of the unsolved word count."""
    opens = np.flatnonzero(first)
    opens = opens[opens < len(ln) - WORDS]
    if not len(opens):
        return float("nan"), np.full(3, np.nan)
    rows = np.array([shape(ln[a : a + WORDS], first[a : a + WORDS]) for a in rng.choice(opens, STRETCHES)])
    return float(np.all((lo <= rows) & (rows <= hi), axis=1).mean()), rows.mean(axis=0)


def main() -> None:
    """Test each constructed-language corpus against the unsolved word shape and reach."""
    rng = np.random.default_rng(480)
    real = [u for i in lp.UNSOLVED for u in rune_units(i=i)]
    lo, hi = interval(real, n=len(real), rng=rng)
    print(f"low {np.round(lo, 3)}; high {np.round(hi, 3)}", flush=True)
    texts = {f"modern {n}": (lp.RAW / "gutenberg" / f"{n}.txt").read_text("utf-8", "ignore") for n in PROSE}
    texts |= {k: clean(gutenberg(*v)) for k, v in GUT.items()}
    texts |= {k: clean(tatoeba(v)) for k, v in TATOEBA.items()}
    texts |= {k: clean(wiki(v)) for k, v in WIKI.items()}
    for tag, raw in texts.items():
        ln, first, rs = spelt(raw)
        got = shape(ln, first)
        stream = np.array([r for w in rs for r in w])
        at = rng.integers(0, len(stream) - HEAD, HEADS)
        heads = HELD.score_batch(np.stack([stream[a : a + HEAD] for a in at]))
        share, _mean = stretches(ln, first=first, lo=lo, hi=hi, rng=rng)
        print(
            f"{tag}: words {len(ln)}; shape {np.round(got, 3)}; inside {bool(np.all((lo <= got) & (got <= hi)))}; "
            f"stretches inside {share:.3f}; heads {heads.mean():.3f}, best {heads.max():.3f}, "
            f"reach {(heads >= -4.5).mean():.3f}; distinct runes {len(set(stream.tolist()))}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
