"""Roadmap #050: part 1's own bearing and measure fitted on its regular pages, the raggedness of each part's image
lines, and the share of each part's transcription lines that #004.1 paired with equal rune counts.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.page_geometry.part_one_measure
"""

import sys
from functools import partial

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.forensics.page_geometry import part_one_leading as bb
from liber_primus.forensics.page_geometry import proportional_face_widths as ab4
from liber_primus.statistics.line_breaking import breaks_before_ciphertext as ay
from liber_primus.statistics.line_breaking import side_bearing_widths as au
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

STRETCH = 50
BEARINGS = range(0, 31, 5)
EXTRA = (0, 50, 100, 150, 200)
OWN = 0.70
BEAT = 0.05
SHORT = 0.8
LESS = 0.15
PART1 = 16


def share(pages: list[list[str]], gw: np.ndarray, space: float, c: float, e: float) -> float:
    """Return the share of breaks reproduced by the pages under a bearing and extra measure."""
    hit = total = 0
    for page in pages:
        paras, scored = ay.paragraphs(pages=[page])
        limit = max(au.widths(p=[x], gw=gw, c=c).sum() + space * (len(x) - 1) for p in paras for x in p) + e
        for p, keep in zip(paras, scored, strict=True):
            got = ag3.wrap(
                w=au.widths(p=p, gw=gw, c=c), space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH)
            )
            hit += len(keep & got)
            total += len(keep)
    return hit / total


def main() -> None:
    """Fit the part 1 bearing and measure on the regular pages and score the held-out pages."""
    gw, space = ae2.widths(), af1.fit()
    pages = [pg for s in range(7) for pg in ay.lines(seg=s)]
    fit = [pg for img, pg in zip(bb.IMAGES, pages, strict=True) if img in bb.SAME_LEADING]
    held = [pg for img, pg in zip(bb.IMAGES, pages, strict=True) if img not in bb.SAME_LEADING]
    grid = [(share(pages=fit, gw=gw, space=space, c=c, e=e), c, e) for c in BEARINGS for e in EXTRA]
    f, c, e = max(grid)
    own = share(pages=held, gw=gw, space=space, c=c, e=e)
    base = share(pages=held, gw=gw, space=space, c=15, e=0)
    print(f"python {sys.version.split()[0]}; part-1 pages fit {len(fit)}, held out {len(held)}")
    print(f"BC1 best fit bearing {c} px, measure +{e} px ({f:.3f}); held out {own:.3f}; part 2's setting {base:.3f}")
    print(f"   part 1 has its own width rule {own >= OWN and own - base >= BEAT}")
    d = np.load(lp.GLYPHS)
    spread: dict[int, list[float]] = {1: [], 2: []}
    short: dict[int, list[float]] = {1: [], 2: []}
    lines: dict[int, int] = {1: 0, 2: 0}
    for p in sorted(set(d["page"])):
        b = d["box"][d["page"] == p]
        ls = [idx for idx in ab4.lines(b) if len(idx)]
        k = 1 if int(p) <= PART1 else 2
        lines[k] += len(ls)
        ext = np.array([b[idx, 3].max() - b[idx, 2].min() for idx in ls[:-1]], float)
        if len(ext) >= 3:
            spread[k].append(float(ext.std()))
            short[k].append(float(np.mean(ext < SHORT * ext.max())))
    lo, hi = np.percentile(spread[2], (5, 95))
    print(
        f"BC2 line-extent sd per page: part 1 median {np.median(spread[1]):.1f} px; part 2 median "
        f"{np.median(spread[2]):.1f} (5-95% {lo:.1f}-{hi:.1f})"
    )
    print(
        f"   short lines: part 1 {np.median(short[1]):.3f}, part 2 {np.median(short[2]):.3f}; "
        f"part 1 tighter {np.median(spread[1]) < lo}"
    )
    master = {1: 0, 2: 0}
    for s, page in t3.pages():
        master[1 if s < 7 else 2] += sum(any(c in lp.IDX for c in x) for x in page.split("/"))
    paired = {k: lines[k] / master[k] for k in (1, 2)}
    print(
        f"BC3 store lines over master lines: part 1 {lines[1]}/{master[1]} = {paired[1]:.3f}; "
        f"part 2 {lines[2]}/{master[2]} = {paired[2]:.3f}"
    )
    print(f"   part 1's line ends less faithful {paired[2] - paired[1] >= LESS}")


if __name__ == "__main__":
    main()
