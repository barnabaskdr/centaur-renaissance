"""Digraphic (Playfair-style) test: a cipher acting on rune pairs never maps a pair to two equal runes, so doublets
could only straddle pair boundaries and would sit at one parity. Doublet positions mod 2 from segment, page and word
start.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.pair_cipher_parity
"""

import sys

from scipy.stats import binomtest

from liber_primus.core import gematria as lp
from liber_primus.keysearch.page_level.page_restart_depth import pages


def main():
    """Print doublet index parity counts from segment, page and word starts."""
    segs = lp.segments()
    print(f"python {sys.version.split()[0]}; doublet second-rune index parity (0 = even)")
    for name, streams in (
        ("segment start", [[r for w in segs[i][0] for r in w] for i in lp.UNSOLVED]),
        ("page start", [list(x) for _, x in pages()]),
    ):
        par = [j % 2 for s in streams for j in range(1, len(s)) if s[j] == s[j - 1]]
        k = sum(par)
        print(f"   from {name:13s}: odd {k} of {len(par)}; binomial p {binomtest(k, len(par)).pvalue:.4f}")
    par = []
    for i in lp.UNSOLVED:
        ws = segs[i][0]
        flat = [(r, j) for w in ws for j, r in enumerate(w)]
        par += [flat[n][1] % 2 for n in range(1, len(flat)) if flat[n][0] == flat[n - 1][0] and flat[n][1] > 0]
    print(
        f"   within words, from word start: odd {sum(par)} of {len(par)}; binomial p {binomtest(sum(par), len(par)).pvalue:.4f}"
    )


if __name__ == "__main__":
    sys.exit(main())
