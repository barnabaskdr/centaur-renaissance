"""Roadmap #066: whether LP2's word lengths fit other English without its articles, which common two-rune words must
also go to close LP2's two-rune deficit, and LP2's run lengths against 3301's signed-message sentences.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.two_rune_deficit
"""

import re
import sys
from collections import Counter

import numpy as np
from scipy.stats import ks_2samp

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods import final_word_shift_segments as bl
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh
from liber_primus.statistics.word_length_english import article_merging as br
from liber_primus.statistics.word_length_english import neighbour_word_lengths as bp
from liber_primus.statistics.word_length_english import short_word_references as bq

BLOCKS = 200
FITS = 0.05
WITHIN = 2.0
TEXTS = (
    "Blake, Songs of Innocence and of Experience",
    "Yeats, Poems (Gutenberg 38877)",
    "Matthew (KJV)",
    "Emerson, Self-Reliance",
    "Guest, Mabinogion",
)


def fit(x: np.ndarray, ref: np.ndarray, rng) -> tuple[float, float]:
    """Return LP2's chi/df against the reference and the 95th percentile of its contiguous blocks."""
    dist = bp.counts(ref)
    starts = rng.integers(0, len(ref) - len(x), size=BLOCKS)
    return bq.chi_df(x, dist=dist), float(
        np.percentile([bq.chi_df(ref[s : s + len(x)], dist=dist) for s in starts], 95)
    )


def residual(x: np.ndarray, *, ref: np.ndarray, k: int) -> float:
    """Return the standardised residual of the k-rune word count."""
    dist = bp.counts(ref)
    exp = dist[k - 1] / dist.sum() * len(x)
    return float((bp.counts(x)[k - 1] - exp) / np.sqrt(exp))


def other_english(x, *, rng) -> None:
    """Compare LP2 with other English as written and without articles."""
    raw = k1.raw_texts()
    print("BS1 LP2 against other English, as written and without THE, A, AN (chi/df against blocks' 95th percentile):")
    holds, skipped = [], []
    for name in TEXTS:
        words = [w for w in e6.words(text=raw[name]) if w]
        if len(words) < 2 * len(x):
            skipped.append(name)
            continue
        cells = []
        for drop in ((), br.ARTICLES):
            real, top = fit(x, np.array([len(w) for w in words if tuple(w) not in drop]), rng)
            cells.append((real, top, real <= top))
        if cells[1][2] and not cells[0][2]:
            holds.append(name)
        print(
            f"   {name}: words {len(words)}; as written {cells[0][0]:.1f} (<= {cells[0][1]:.1f}) {cells[0][2]}; "
            f"without articles {cells[1][0]:.1f} (<= {cells[1][1]:.1f}) {cells[1][2]}"
        )
    print(f"   skipped {skipped or 'none'}; fit holds beyond P&P in {holds or 'none'}")


def short_words(x, *, rng) -> None:
    """Remove common two-rune words until the two-rune deficit closes."""
    words = [tuple(w) for w in e6.words(text=e6.body("pg1342.txt")) if w and tuple(w) not in br.ARTICLES]
    order = [w for w, _ in Counter(w for w in words if len(w) == 2).most_common()]
    removed: list[tuple[int, ...]] = []
    ref = np.array([len(w) for w in words])
    while abs(residual(x, ref=ref, k=2)) > WITHIN and len(removed) < len(order):
        removed.append(order[len(removed)])
        ref = np.array([len(w) for w in words if w not in removed])
    real, top = fit(x, ref, rng)
    print(f"BS2 two-rune words removed after the articles, commonest first, until |residual| <= {WITHIN}:")
    print(f"   removed {len(removed)}: {', '.join(lp.latin(w) for w in removed)}")
    print(f"   two-rune residual {residual(x, ref=ref, k=2):+.1f}; one-rune residual {residual(x, ref=ref, k=1):+.1f}")
    print(f"   chi/df {real:.1f} (<= {top:.1f}) fits {real <= top}")


def message_runs() -> list[int]:
    """Return words per lower-case sentence of 3301's signed messages, as #059.2 splits them."""
    out = []
    for chunks in bl.messages(lower=True).values():
        for c in chunks:
            for s in re.split(r"[.!?]", c):
                alpha = [t for t in re.findall(r"\S+", s) if re.fullmatch(r"[A-Za-z']+", t)]
                alpha = [t for t in alpha if any(ch.islower() for ch in t)]
                if len(alpha) >= bl.MIN_WORDS:
                    out.append(len([w for w in e6.words(text=" ".join(alpha)) if w]))
    return out


def runs(lp2) -> None:
    """Compare LP2 run lengths with 3301 signed messages and own prose."""
    n2 = [len(r) for r in lp2]
    print(f"BS3 words per run: LP2 runs {len(n2)}, median {np.median(n2):.0f}, mean {np.mean(n2):.1f}")
    for name, ns in (
        ("3301's signed messages", message_runs()),
        ("LP1 own prose", [len(r) for r in bj.runs(segs=[i for i in bh.LP1 if i != bh.KOAN])]),
    ):
        p = float(ks_2samp(n2, ns).pvalue)
        print(f"   {name}: sentences {len(ns)}, median {np.median(ns):.0f}, mean {np.mean(ns):.1f}; KS p {p:.2g}")
        if name == "3301's signed messages":
            print(f"   LP2 runs fit 3301's message sentences {p >= FITS}")


def main() -> None:
    """Run the other-English, short-word and run-length tests."""
    rng = np.random.default_rng(3301)
    lp2 = bj.runs(segs=lp.UNSOLVED)
    x = np.array([w for r in lp2 for w in r])
    print(f"python {sys.version.split()[0]}; blocks {BLOCKS}")
    other_english(x=x, rng=rng)
    short_words(x=x, rng=rng)
    runs(lp2=lp2)


if __name__ == "__main__":
    main()
