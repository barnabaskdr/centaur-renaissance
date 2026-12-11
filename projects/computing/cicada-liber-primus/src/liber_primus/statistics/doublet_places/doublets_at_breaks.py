"""Roadmap #051: the doublet rate across the unsolved pages' line and page breaks, and in each unsolved segment's first
100 runes against the rest.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.doublets_at_breaks
"""

import itertools
import re
import sys

from scipy.stats import binom

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

ALPHA = 0.01
START = 100
MIN_RUNES = 50


def pages() -> list[tuple[int, list[list[int]]]]:
    """Return (segment, rune lists per line) for every unsolved page, lines kept as af1.pages keeps them."""
    out = []
    for s, page in t3.pages():
        if s in lp.UNSOLVED:
            ls = [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", x) for x in page.split("/")]
            out.append((s, [[lp.IDX[c] for c in x if c in lp.IDX] for x in ls if any(c in lp.IDX for c in x)]))
    return out


def lower(k: int, n: int, p0: float, p1: float) -> tuple[float, float]:
    """Return the lower-tail p of k against p0, and the test's power if the true rate is p1."""
    crit = int(binom.ppf(ALPHA, n, p0))
    while binom.cdf(crit, n, p0) >= ALPHA and crit >= 0:
        crit -= 1
    return float(binom.cdf(k, n, p0)), float(binom.cdf(crit, n, p1)) if crit >= 0 else 0.0


def upper(k: int, n: int, p0: float, p1: float) -> tuple[float, float]:
    """Return the upper-tail p of k against p0, and the test's power if the true rate is p1."""
    crit = int(binom.isf(ALPHA, n, p0))
    while binom.sf(crit - 1, n, p0) >= ALPHA:
        crit += 1
    return float(binom.sf(k - 1, n, p0)), float(binom.sf(crit - 1, n, p1))


def main() -> None:
    """Test the doublet rate at line and page breaks and in each segment first 100 runes."""
    segs = lp.segments()
    streams = {i: [r for w in segs[i][0] for r in w] for i in lp.UNSOLVED}
    streams = {i: s for i, s in streams.items() if len(s) > MIN_RUNES}
    pairs = sum(len(s) - 1 for s in streams.values())
    doublets = sum(sum(a == b for a, b in itertools.pairwise(s)) for s in streams.values())
    rate = doublets / pairs
    print(f"python {sys.version.split()[0]}; unsolved doublets {doublets} of {pairs} pairs, rate {rate:.4f}")
    line_pairs, page_pairs = [], []
    ps = pages()
    for k, (s, ls) in enumerate(ps):
        line_pairs += [(a[-1], b[0]) for a, b in itertools.pairwise(ls)]
        if k + 1 < len(ps) and ps[k + 1][0] == s and ls:
            page_pairs.append((ls[-1][-1], ps[k + 1][1][0]))
    n, k = len(line_pairs), sum(a == b for a, b in line_pairs)
    p_up, _ = upper(k=k, n=n, p0=rate, p1=1 / lp.N)
    p_low, power = lower(k=k, n=n, p0=1 / lp.N, p1=rate)
    print(f"BD1 line-break pairs {n}; power against 1/29 at the book rate {power:.3f}")
    print(f"   doublets {k} (rate {k / n:.4f}); expected {n * rate:.1f} at the book rate, {n / lp.N:.1f} at 1/29")
    print(f"   upper-tail p against the book rate {p_up:.4f}; lower-tail p against 1/29 {p_low:.4f}")
    print(f"   unchecked across lines {p_up < ALPHA}; checked like other pairs {p_low < ALPHA and p_up >= ALPHA}")
    m = sum(a == b for a, b in page_pairs)
    print(
        f"   page-break pairs {len(page_pairs)}: doublets {m}; expected {len(page_pairs) * rate:.1f} at the book rate"
    )
    first = sum(sum(a == b for a, b in itertools.pairwise(s)) for s in streams.values())
    n1 = sum(min(len(s), START) - 1 for s in streams.values())
    rest_k, rest_n = doublets - first, pairs - n1
    p, power = upper(k=first, n=n1, p0=rest_k / rest_n, p1=1 / lp.N)
    print(f"BD2 segments {len(streams)}; first {START} runes: pairs {n1}, doublets {first} (rate {first / n1:.4f})")
    print(f"   rest: pairs {rest_n}, doublets {rest_k} (rate {rest_k / rest_n:.4f}); power against 1/29 {power:.3f}")
    print(f"   upper-tail p {p:.4f}; deficit takes time to start {p < ALPHA}")


if __name__ == "__main__":
    main()
