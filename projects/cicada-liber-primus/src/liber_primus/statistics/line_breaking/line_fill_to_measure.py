"""Round #397: line-justification fill: the unsolved words thinned, wrapped by TeX, then each line filled with runes to
the measure. Line-width spread and fill share of those plants, unfilled wraps the contrast, against the real lines.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.line_fill_to_measure
"""

import itertools
import os
import sys
from functools import partial

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3

Q, PLANTS, STRETCH, BEARING = 0.095, 20, 50, 15
RUNES = list(lp.IDX)


def width(word: str, gw: np.ndarray) -> float:
    """Return the width of a word from the glyph widths and bearing."""
    return float(gw[[lp.IDX[c] for c in word]].sum()) + BEARING * len(word)


def line_width(line: list[str], *, gw: np.ndarray, space: float) -> float:
    """Return the width of a line with its word spaces."""
    return sum(width(w, gw) for w in line) + space * (len(line) - 1)


def wrapped(words: list[str], *, gw: np.ndarray, space: float, limit: float) -> list[list[str]]:
    """Wrap words by TeX demerits at the limit and return the lines."""
    w = np.array([width(x, gw) for x in words])
    cuts = sorted(ag3.wrap(w=w, space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH)))
    edges = [0, *cuts, len(words)]
    return [words[a:b] for a, b in itertools.pairwise(edges)]


def fill(
    line: list[str], *, gw: np.ndarray, space: float, limit: float, rng: np.random.Generator
) -> tuple[list[str], int]:
    """Insert random runes at random places, stopping at the first that would pass the measure."""
    line, added = list(line), 0
    for r in rng.permutation(RUNES * 3):
        at = int(rng.integers(len(line)))
        word = line[at]
        pos = int(rng.integers(len(word) + 1))
        trial = [*line[:at], word[:pos] + r + word[pos:], *line[at + 1 :]]
        if line_width(trial, gw=gw, space=space) > limit:
            break
        line, added = trial, added + 1
    return line, added


def spread(paras: list[list[list[str]]], gw: np.ndarray, space: float) -> float:
    """Return the sd of line widths over all non-final lines."""
    return float(np.std([line_width(ln, gw=gw, space=space) for p in paras for ln in p[:-1]]))


def plant(
    paras: list, gw: np.ndarray, space: float, limit: float, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Thin the words, wrap, fill each line to the measure and return spread and fill share."""
    thin = [
        wrapped(
            ["".join(c for c in w if rng.random() >= Q) or w[0] for ln in p for w in ln],
            gw=gw,
            space=space,
            limit=limit,
        )
        for p in paras
    ]
    filled, added, total = [], 0, 0
    for p in thin:
        out = []
        for ln in p[:-1]:
            new, n = fill(ln, gw=gw, space=space, limit=limit, rng=rng)
            out.append(new)
            added += n
        out.append(p[-1])
        total += sum(len(w) for ln in out for w in ln)
        filled.append(out)
    return spread(thin, gw, space), spread(filled, gw, space), added / total


def main() -> None:
    """Compare the filled and unfilled plants with the real lines."""
    rng = np.random.default_rng(397)
    paras = ag3.runs(join=False)[0]
    gw = ae2.widths()
    space = af1.fit()
    limit = max(line_width(ln, gw=gw, space=space) for p in paras for ln in p)
    print(f"python {sys.version.split()[0]}; paragraphs {len(paras)}; space {space}; measure {limit:.0f}", flush=True)
    rows = [plant(paras, gw, space, limit, rng) for _ in range(PLANTS)]
    bare, full, share = np.array(rows).T
    print(
        f"unfilled wraps sd {bare.min():.1f}-{bare.max():.1f}; filled sd {full.min():.1f}-{full.max():.1f}; "
        f"fill share {share.min():.4f}-{share.max():.4f}",
        flush=True,
    )
    rewrap = [wrapped([w for ln in p for w in ln], gw=gw, space=space, limit=limit) for p in paras]
    print(f"rewrap of the real words, unthinned, sd {spread(rewrap, gw, space):.1f}", flush=True)
    if not os.environ.get("CONTROLS_ONLY"):
        print(f"real lines sd {spread(paras, gw, space):.1f}", flush=True)


if __name__ == "__main__":
    main()
