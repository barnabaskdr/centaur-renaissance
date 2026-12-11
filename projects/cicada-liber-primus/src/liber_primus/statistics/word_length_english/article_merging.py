"""Roadmap #065: LP2's word lengths against English with its articles merged into the next word, run lengths with the
articles removed, and the article rate of 3301's own solved prose.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.article_merging
"""

import re
import sys

import numpy as np
from scipy.stats import binomtest, ks_2samp

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh
from liber_primus.statistics.word_length_english import neighbour_word_lengths as bp
from liber_primus.statistics.word_length_english import short_word_references as bq

BLOCKS = 200
ALPHA = 0.01
FITS = 0.05
THE, A, AN = (tuple(w) for w in e6.words(text="THE A AN"))
ARTICLES = (THE, A, AN)


def merged(words: list[list[int]], join: tuple[tuple[int, ...], ...], one: bool) -> np.ndarray:
    """Return word lengths with each word in join added to the next word's length, or THE counted as one rune."""
    out, carry = [], 0
    for w in words:
        if tuple(w) in join:
            carry += len(w)
            continue
        out.append(1 if one and tuple(w) == THE else len(w) + carry)
        carry = 0
    return np.array(out)


def references(lp2, *, rng) -> None:
    """Compare LP2 lengths with English with articles merged into the next word."""
    pp = e6.words(text=e6.body("pg1342.txt"))
    rows = {
        "P&P with THE joined to the next word": merged(pp, join=(THE,), one=False),
        "P&P with THE, A, AN joined to the next word": merged(pp, join=ARTICLES, one=False),
        "P&P with THE as one rune": merged(pp, join=(), one=True),
    }
    x = np.array([w for r in lp2 for w in r])
    print(f"BR1 LP2 words {len(x)}; chi/df against each reference and its blocks' 95th percentile:")
    for name, ref in rows.items():
        dist = bp.counts(ref)
        starts = rng.integers(0, len(ref) - len(x), size=BLOCKS)
        top = float(np.percentile([bq.chi_df(ref[s : s + len(x)], dist=dist) for s in starts], 95))
        real = bq.chi_df(x, dist=dist)
        exp = dist[1] / dist.sum() * len(x)
        two = (bp.counts(x)[1] - exp) / np.sqrt(exp)
        print(
            f"   {name}: mean {ref.mean():.2f}; LP2 {real:.1f} (<= {top:.1f}) fits {real <= top}; two-rune {two:+.1f}"
        )


def runs(lp2) -> None:
    """Print words per run with and without articles."""
    n2 = [len(r) for r in lp2]
    print(f"BR2 words per run: LP2 median {np.median(n2):.0f}, mean {np.mean(n2):.1f}")
    for name, drop in (("P&P as written", ()), ("P&P without THE, A, AN", ARTICLES)):
        ns = []
        for s in re.split(r"[.!?]", e6.body("pg1342.txt")):
            k = sum(1 for w in e6.words(text=s) if w and tuple(w) not in drop)
            if k:
                ns.append(k)
        p = float(ks_2samp(n2, ns).pvalue)
        print(f"   {name}: median {np.median(ns):.0f}, mean {np.mean(ns):.1f}; KS p {p:.2g}; explains {p >= FITS}")


def rate(words: list[list[int]]) -> tuple[int, int]:
    """Return the article count and the word count."""
    return sum(tuple(w) in ARTICLES for w in words), len(words)


def articles() -> None:
    """Print the article rate of 3301 own prose, the koan and Pride and Prejudice."""
    plain = dict(zip(lp.SOLVED_PLAIN, lp.plain_segments(), strict=True))
    own = rate([w for i, ws in plain.items() if i != bh.KOAN for w in ws])
    koan = rate(plain[bh.KOAN])
    pp = rate(e6.words(text=e6.body("pg1342.txt")))
    print("BR3 THE, A and AN per 100 words:")
    for name, (k, n) in (("3301's own solved prose", own), ("koan", koan), ("Pride and Prejudice", pp)):
        print(f"   {name}: {k} of {n} words, {100 * k / n:.1f}")
    p = float(binomtest(own[0], own[1], pp[0] / pp[1], alternative="less").pvalue)
    print(f"   3301 below P&P: p {p:.3g}; drops articles {p < ALPHA}")


def main() -> None:
    """Run the merging, run-length and article-rate tests."""
    rng = np.random.default_rng(3301)
    lp2 = bj.runs(segs=lp.UNSOLVED)
    print(f"python {sys.version.split()[0]}; blocks {BLOCKS}")
    references(lp2=lp2, rng=rng)
    runs(lp2=lp2)
    articles()


if __name__ == "__main__":
    main()
