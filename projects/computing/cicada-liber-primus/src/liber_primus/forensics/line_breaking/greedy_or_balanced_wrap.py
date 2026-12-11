"""Roadmap #027.3: whether the unsolved pages' paragraphs were wrapped greedily or by minimum raggedness, rewrapping
each with #027.1's separator width at the widest observed line and counting the observed breaks each rule
reproduces.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.line_breaking.greedy_or_balanced_wrap
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1

MARGIN = 0.10


def paragraphs(pages: list[list[str]]) -> list[list[list[str]]]:
    """Return paragraphs as lists of lines, each line its words, splitting after a line that ends in ENDS."""
    out = []
    for ls in pages:
        para: list[list[str]] = []
        for x in ls:
            para.append([w for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w])
            if x[-1] in aa4.ENDS:
                out.append(para)
                para = []
        if para:
            out.append(para)
    return [p for p in out if len(p) > 1]


def greedy(w: np.ndarray, space: float, limit: float) -> set[int]:
    """Return the break indices of a greedy wrap of word widths at a line limit."""
    cuts, run = set(), w[0]
    for i in range(1, len(w)):
        if run + space + w[i] > limit:
            cuts.add(i)
            run = w[i]
        else:
            run += space + w[i]
    return cuts


def optimal(w: np.ndarray, *, space: float, limit: float) -> set[int]:
    """Return the break indices of the minimum-raggedness wrap of word widths at a line limit."""
    n = len(w)
    best, back = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            span = w[i:j].sum() + space * (j - i - 1)
            if span > limit:
                break
            cost = best[i] + (0.0 if j == n else (limit - span) ** 2)
            if cost < best[j]:
                best[j], back[j] = cost, i
    cuts, j = set(), n
    while j:
        j = back[j]
        if j:
            cuts.add(int(j))
    return cuts


def main() -> None:
    """Rewrap each paragraph both ways and count the observed breaks each rule reproduces."""
    gw, space = ae2.widths(), af1.fit()
    paras = paragraphs(pages=af1.pages())
    lines = [line for p in paras for line in p]
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for x in lines)
    hits, total = {"greedy": 0, "optimal": 0}, 0
    for p in paras:
        w = np.array([gw[[lp.IDX[c] for c in word]].sum() for line in p for word in line])
        observed = set(np.cumsum([len(line) for line in p])[:-1].tolist())
        total += len(observed)
        hits["greedy"] += len(observed & greedy(w=w, space=space, limit=limit))
        hits["optimal"] += len(observed & optimal(w=w, space=space, limit=limit))
    share = {k: v / total for k, v in hits.items()}
    lead = share["greedy"] - share["optimal"]
    verdict = "greedy" if lead >= MARGIN else "optimal" if -lead >= MARGIN else "undecided"
    print(f"python {sys.version.split()[0]}; paragraphs {len(paras)}, lines {len(lines)}, breaks inside {total}")
    print(f"AF3 separator {space:.0f} px, limit {limit:.0f} px (widest line)")
    print(f"   breaks reproduced: greedy {share['greedy']:.3f}, minimum raggedness {share['optimal']:.3f}; {verdict}")


if __name__ == "__main__":
    main()
