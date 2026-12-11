"""Roadmap #027.1: round #026.2's pixel model with every separator given one fitted width, fitted on the even-numbered
breaks and scored on the odd-numbered ones against shuffled nulls.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.line_breaking.separator_width_fit
"""

import itertools
import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

GRID = np.arange(0, 81)
CLEAN = 0.05


def pages() -> list[list[str]]:
    """Return each unsolved page's lines, keeping runes and separators only."""
    out = []
    for s, page in t3.pages():
        if s not in lp.UNSOLVED:
            continue
        ls = [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", x) for x in page.split("/")]
        out.append([x for x in ls if any(c in lp.IDX for c in x)])
    return out


def width(text: str, gw: np.ndarray, space: float) -> float:
    """Return a run of runes and separators' ink width, a separator counting as one space."""
    return float(sum(gw[lp.IDX[c]] for c in text if c in lp.IDX) + space * sum(c in aa4.SEPARATORS for c in text))


def breaks() -> list[tuple[str, str]]:
    """Return (line, next line's first word) per full-width unsolved line with a next line, as #026.2 picks them."""
    out = []
    for ls in pages():
        for x, nxt in itertools.pairwise(ls):
            first = re.split(rf"[{re.escape(aa4.SEPARATORS)}]", nxt.lstrip(aa4.SEPARATORS))[0]
            if x[-1] not in aa4.ENDS and first:
                out.append((x, first))
    return out


def measure(rows: list[tuple[str, str]], gw: np.ndarray, space: float) -> tuple[np.ndarray, np.ndarray]:
    """Return line widths and next-word widths, the word carrying the space before it."""
    line = np.array([width(text=x, gw=gw, space=space) for x, _ in rows])
    word = np.array([width(text=w, gw=gw, space=space) + space for _, w in rows])
    return line, word


def fit() -> float:
    """Return the separator width minimising the pixel model's violations on the even-numbered breaks."""
    gw, rows = ae2.widths(), breaks()[::2]
    rates = [ae2.violations(*measure(rows=rows, gw=gw, space=float(s))) for s in GRID]
    return float(GRID[int(np.argmin(rates))])


def main() -> None:
    """Fit the separator width on even breaks and score the odd breaks against shuffled nulls."""
    gw, rows = ae2.widths(), breaks()
    rng = np.random.default_rng(3301)
    space = fit()
    fit_rate = ae2.violations(*measure(rows=rows[::2], gw=gw, space=space))
    line, word = measure(rows=rows[1::2], gw=gw, space=space)
    held = ae2.violations(line=line, word=word)
    null = np.array([ae2.violations(line=line, word=rng.permutation(word)) for _ in range(ae2.NULLS)])
    print(
        f"python {sys.version.split()[0]}; breaks {len(rows)}, fitted on {len(rows[::2])}; grid {GRID[0]}-{GRID[-1]} px"
    )
    print(
        f"AF1 fitted separator width {space:.0f} px (median rune {np.median(gw):.1f} px); fit violations {fit_rate:.3f}"
    )
    print(
        f"   held-out violations {held:.3f}; null mean {null.mean():.3f}, 5th percentile {np.percentile(null, 5):.3f}; "
        f"clean fit {held <= CLEAN and held < np.percentile(null, 5)}"
    )


if __name__ == "__main__":
    main()
