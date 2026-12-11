"""Roadmap #026.2: whether the unsolved pages' lines were broken at a pixel width or at a rune count. Ink widths come
from each rune's median glyph width in #004.1's boxes; a break violates a limit when the next word would have
fitted.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.line_breaking.pixel_or_count_breaks
"""

import itertools
import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

LIMIT_PCT = 95
NULLS = 1000
MARGIN = 0.10


def widths() -> np.ndarray:
    """Return each rune median glyph width from the glyph boxes."""
    d = np.load(lp.GLYPHS)
    w = d["box"][:, 3] - d["box"][:, 2]
    return np.array([np.median(w[d["y"] == r]) for r in range(lp.N)])


def breaks() -> list[tuple[list[int], list[int]]]:
    """Return (line runes, next line's first word runes) for every full-width unsolved line with a next line."""
    out = []
    for s, page in t3.pages():
        if s not in lp.UNSOLVED:
            continue
        ls = [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", x) for x in page.split("/")]
        ls = [x for x in ls if any(c in lp.IDX for c in x)]
        for x, nxt in itertools.pairwise(ls):
            first = re.split(rf"[{re.escape(aa4.SEPARATORS)}]", nxt.lstrip(aa4.SEPARATORS))[0]
            if x[-1] not in aa4.ENDS and first:
                out.append(([lp.IDX[c] for c in x if c in lp.IDX], [lp.IDX[c] for c in first]))
    return out


def violations(line: np.ndarray, word: np.ndarray) -> float:
    """Return the share of breaks where the next word would still have fitted under the limit."""
    limit = np.percentile(line, LIMIT_PCT)
    return float(np.mean(line + word <= limit))


def main() -> None:
    """Compare break violations under a pixel limit with a rune-count limit and nulls."""
    gw = widths()
    rows = breaks()
    px = np.array([gw[x].sum() for x, _ in rows]), np.array([gw[w].sum() for _, w in rows])
    ct = np.array([len(x) for x, _ in rows], float), np.array([len(w) for _, w in rows], float)
    rng = np.random.default_rng(3301)
    print(
        f"python {sys.version.split()[0]}; full-width lines with a next line {len(rows)}; limit at percentile {LIMIT_PCT}"
    )
    rate = {}
    for name, (line, word) in (("pixel", px), ("count", ct)):
        rate[name] = violations(line=line, word=word)
        null = np.array([violations(line=line, word=rng.permutation(word)) for _ in range(NULLS)])
        rate[name + " null"] = float(np.percentile(null, 5))
        print(
            f"AE2 {name}: line median {np.median(line):.1f}, limit {np.percentile(line, LIMIT_PCT):.1f}; violations "
            f"{rate[name]:.3f}; null mean {null.mean():.3f}, 5th percentile {rate[name + ' null']:.3f}"
        )
    wins = rate["pixel"] <= rate["count"] - MARGIN and rate["pixel"] < rate["pixel null"]
    print(f"   pixel model wins {wins}")


if __name__ == "__main__":
    main()
