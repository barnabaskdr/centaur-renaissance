"""Roadmap #049: whether part 1's pages at part 2's leading follow part 2's breaking model, and part 1's breaks with
the lines #004.1 could not find in the images removed.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.page_geometry.part_one_leading
"""

import sys
from functools import partial

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.statistics.line_breaking import breaks_before_ciphertext as ay
from liber_primus.statistics.line_breaking import side_bearing_widths as au

IMAGES = ["01", *(f"{k:02d}" for k in range(3, 17))]
SAME_LEADING = {"03", "04", "08", "10", "11", "16"}
UNFOUND = {(2, 12): 30, (3, 5): 7, (3, 6): 23, (3, 7): 17, (3, 8): 24, (3, 9): 5, (7, 5): 2}
STRETCH = 50
BEARING = 15
FOLLOWS = 0.80
MARGIN = 0.10


def shares(pieces: list[list[list[str]]], gw: np.ndarray, space: float) -> tuple[float, float, int]:
    """Return TeX and greedy shares over pages given as lists of line runs, each page at its own widest line."""
    wt = gw + BEARING
    tex = greedy = total = 0
    for runs in pieces:
        paras, scored = [], []
        for run in runs:
            p, s = ay.paragraphs(pages=[run])
            paras += p
            scored += s
        limit = max(au.widths(p=[x], gw=gw, c=BEARING).sum() + space * (len(x) - 1) for p in paras for x in p)
        for p, keep in zip(paras, scored, strict=True):
            w = np.array([wt[[lp.IDX[c] for c in wd]].sum() for ln in p for wd in ln])
            tex += len(keep & ag3.wrap(w=w, space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH)))
            greedy += len(keep & af3.greedy(w=w, space=space, limit=limit))
            total += len(keep)
    return tex / total, greedy / total, total


def verdict(tex: float, greedy: float) -> str:
    """Return balanced, greedy or undecided from the tex and greedy break shares and the margin."""
    return "balanced" if tex - greedy >= MARGIN else "greedy" if greedy - tex >= MARGIN else "undecided"


def main() -> None:
    """Score part 1 pages under both breaking rules at part 2 leading, with and without the unfound lines."""
    gw, space = ae2.widths(), af1.fit()
    pages = [pg for s in range(7) for pg in ay.lines(seg=s)]
    d = np.load(lp.GLYPHS)
    if len(pages) != len(IMAGES):
        raise ValueError(f"{len(pages)} master pages for {len(IMAGES)} images")
    for img, pg in zip(IMAGES, pages, strict=True):
        glyphs, runes = int(np.sum(d["page"] == img)), sum(c in lp.IDX for x in pg for c in x)
        if glyphs > runes:
            raise ValueError(f"image {img} has {glyphs} glyphs for {runes} master runes")
    print(f"python {sys.version.split()[0]}; part-1 pages {len(pages)}, matched in order")
    for label, keep in (("six pages at part 2's leading", True), ("other part-1 pages", False)):
        group = [[pg] for img, pg in zip(IMAGES, pages, strict=True) if (img in SAME_LEADING) == keep]
        tex, greedy, n = shares(pieces=group, gw=gw, space=space)
        print(
            f"BB1 {label}: pages {len(group)}, breaks {n}; TeX {tex:.3f}, greedy {greedy:.3f}; {verdict(tex, greedy)}"
        )
        if keep:
            print(f"   follow part 2's model {tex >= FOLLOWS and tex - greedy >= MARGIN}")
    pieces = []
    for k, pg in enumerate(pages):
        runs, run = [], []
        for n, x in enumerate(pg):
            if (k, n) in UNFOUND:
                count = sum(c in lp.IDX for c in x)
                if count != UNFOUND[(k, n)]:
                    raise ValueError(f"master page {k} line {n} has {count} runes, D1 logged {UNFOUND[(k, n)]}")
                if run:
                    runs.append(run)
                run = []
            else:
                run.append(x)
        if run:
            runs.append(run)
        pieces.append(runs)
    tex, greedy, n = shares(pieces=pieces, gw=gw, space=space)
    print(f"BB2 part 1 without D1's {len(UNFOUND)} unfound lines: breaks {n}; TeX {tex:.3f}, greedy {greedy:.3f}")
    print(f"   against AZ2's 0.578 and 0.517; {verdict(tex, greedy)}")


if __name__ == "__main__":
    main()
