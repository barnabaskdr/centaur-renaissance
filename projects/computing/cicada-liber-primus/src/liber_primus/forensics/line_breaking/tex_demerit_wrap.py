"""Roadmap #028.3 and #028.4: #027.3's rewrap with TeX-style demerits against minimum raggedness, and paragraphs cut at
page ends against paragraphs joined across them, scored on the same inner breaks.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.line_breaking.tex_demerit_wrap
"""

import re
import sys
from collections.abc import Callable
from functools import partial

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1

MARGIN_TEX = 0.05
MARGIN_PAGE = 0.03


def wrap(w: np.ndarray, space: float, limit: float, cost: Callable[[float], float]) -> set[int]:
    """Return the break positions minimising the summed line cost, the last line free."""
    n = len(w)
    best, back = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            span = w[i:j].sum() + space * (j - i - 1)
            if span > limit:
                break
            c = best[i] + (0.0 if j == n else cost(limit - span))
            if c < best[j]:
                best[j], back[j] = c, i
    cuts, j = set(), n
    while j:
        j = back[j]
        if j:
            cuts.add(int(j))
    return cuts


def squared(slack: float) -> float:
    """Return the squared slack, the minimum-raggedness demerit."""
    return slack**2


def tex(slack: float, stretch: float) -> float:
    """Return TeX's demerits for a line, with linepenalty 10 and badness capped at 10,000."""
    return (10 + min(100 * (slack / stretch) ** 3, 10_000)) ** 2


def score(
    paras: list[list[list[str]]], scored: list[set[int]], gw: np.ndarray, space: float, limit: float, cost: Callable
) -> float:
    """Return the share of the scored breaks that the rewrap reproduces."""
    hit = total = 0
    for p, keep in zip(paras, scored, strict=True):
        w = np.array([gw[[lp.IDX[c] for c in word]].sum() for line in p for word in line])
        hit += len(keep & wrap(w=w, space=space, limit=limit, cost=cost))
        total += len(keep)
    return hit / total


def runs(join: bool) -> tuple[list[list[list[str]]], list[set[int]], int]:
    """Return paragraphs with the inner breaks of #027.3's page-cut paragraphs, and the pages continuing one."""
    paras, scored, para, keep, carried = [], [], [], set(), 0
    for ls in af1.pages():
        if para and not join:
            paras.append(para)
            scored.append(keep)
            para, keep = [], set()
        elif para:
            carried += 1
        for k, x in enumerate(ls):
            ws = [w for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            if para and k:
                keep.add(sum(len(line) for line in para))
            para.append(ws)
            if x[-1] in aa4.ENDS:
                paras.append(para)
                scored.append(keep)
                para, keep = [], set()
    if para:
        paras.append(para)
        scored.append(keep)
    return paras, scored, carried


def main() -> None:
    """Rewrap with demerit rules and compare split against joined paragraphs on the inner breaks."""
    gw, space = ae2.widths(), af1.fit()
    split, keep_split, carried = runs(join=False)
    lines = [line for p in split for line in p]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for x in lines)
    inner = [limit - (gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1)) for p in split for x in p[:-1]]
    stretch = float(np.median(inner))
    costs = (squared, partial(tex, stretch=stretch))
    sq, tx = (score(paras=split, scored=keep_split, gw=gw, space=space, limit=limit, cost=c) for c in costs)
    lead = tx - sq
    verdict = "TeX" if lead >= MARGIN_TEX else "minimum raggedness" if -lead >= MARGIN_TEX else "undecided"
    print(
        f"python {sys.version.split()[0]}; separator {space:.0f} px, limit {limit:.0f} px, median slack {stretch:.0f} px"
    )
    print(f"AG3 breaks reproduced: minimum raggedness {sq:.3f}, TeX demerits {tx:.3f}; {verdict}")
    joined, keep_joined, carried = runs(join=True)
    jn = score(paras=joined, scored=keep_joined, gw=gw, space=space, limit=limit, cost=squared)
    lead = jn - sq
    verdict = "flowed across pages" if lead >= MARGIN_PAGE else "page by page" if -lead >= MARGIN_PAGE else "undecided"
    print(f"AG4 pages continuing the previous page's paragraph {carried} of {len(af1.pages())}")
    print(f"   balanced breaks reproduced: cut at page ends {sq:.3f}, joined across them {jn:.3f}; {verdict}")


if __name__ == "__main__":
    main()
