"""Roadmap #047: part 1's page geometry against part 2's, part 1's line breaks at its own measure under balanced and
greedy breaking, and a measure per page for part 2.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.page_geometry.part_geometry
"""

import sys
from functools import partial

import numpy as np
from PIL import Image

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.forensics.page_geometry import proportional_face_widths as ab4
from liber_primus.forensics.page_geometry.print_layout import line_centres
from liber_primus.statistics.line_breaking import breaks_before_ciphertext as ay
from liber_primus.statistics.line_breaking import side_bearing_widths as au
from liber_primus.transcription import image_transcription as d1

PART1 = 16
PART1_SEGMENTS = range(7)
SPLIT = 12
WIDEST = 30
STRETCH = 50
BEARING = 15
MARGIN = 0.10
HELP = 0.02


def geometry() -> None:
    """Print each part page margins, line pitch and measure from the glyph boxes, part 1 against part 2."""
    d = np.load(lp.GLYPHS)
    rows = {}
    for p in sorted(set(d["page"])):
        b = d["box"][d["page"] == p]
        with Image.open(d1.PAGES / f"{p}.jpg") as im:
            size, dpi = im.size, im.info.get("dpi", (0, 0))[0]
        gaps, extents = [], []
        for idx in ab4.lines(b):
            o = idx[np.argsort(b[idx, 2])]
            gaps += list(b[o[1:], 2] - b[o[:-1], 3])
            extents.append(b[o, 3].max() - b[o, 2].min())
        g = np.array(gaps)
        rows[p] = [
            size[0],
            size[1],
            dpi,
            np.median(b[:, 1] - b[:, 0]),
            np.median(g[(g >= 0) & (g < SPLIT)]) if ((g >= 0) & (g < SPLIT)).any() else np.nan,
            np.median(g[(g >= SPLIT) & (g <= WIDEST)]) if ((g >= SPLIT) & (g <= WIDEST)).any() else np.nan,
            np.median(np.diff(sorted(line_centres(b)))) if len(line_centres(b)) > 1 else np.nan,
            np.percentile(extents, 95),
        ]
    one = np.array([v for k, v in rows.items() if int(k) <= PART1], float)
    two = np.array([v for k, v in rows.items() if int(k) > PART1], float)
    print(f"AZ1 pages with glyphs: part 1 {len(one)}, part 2 {len(two)}")
    names = (
        "width px",
        "height px",
        "density",
        "glyph height",
        "within-word gap",
        "word gap",
        "line pitch",
        "extent p95",
    )
    for j, name in enumerate(names):
        lo, hi = np.nanpercentile(two[:, j], (5, 95))
        m = np.nanmedian(one[:, j])
        print(
            f"   {name}: part 1 {m:.1f}; part 2 {np.nanmedian(two[:, j]):.1f} "
            f"(5-95% {lo:.1f}-{hi:.1f}); differs {not lo <= m <= hi}"
        )


def per_page(pages: list[list[str]], *, gw: np.ndarray, space: float, rule: str) -> float:
    """Return the share of scored breaks reproduced with each page's widest line as its measure."""
    wt = gw + BEARING
    hit = total = 0
    for page in pages:
        ps, ss = ay.paragraphs(pages=[page])
        limit = max(au.widths(p=[x], gw=gw, c=BEARING).sum() + space * (len(x) - 1) for p in ps for x in p)
        for p, keep in zip(ps, ss, strict=True):
            w = np.array([wt[[lp.IDX[c] for c in wd]].sum() for ln in p for wd in ln])
            if rule == "tex":
                got = ag3.wrap(w=w, space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH))
            else:
                got = af3.greedy(w=w, space=space, limit=limit)
            hit += len(keep & got)
            total += len(keep)
    return hit / total


def main() -> None:
    """Compare the page geometry of the two parts and rewrap part 1 under balanced and greedy breaking."""
    gw, space = ae2.widths(), af1.fit()
    print(f"python {sys.version.split()[0]}; bearing {BEARING} px, separator {space:.0f} px")
    geometry()
    pages = [pg for s in PART1_SEGMENTS for pg in ay.lines(seg=s)]
    tex, greedy = (per_page(pages=pages, gw=gw, space=space, rule=r) for r in ("tex", "greedy"))
    ps, ss = ay.paragraphs(pages=pages)
    single = sum(ay.hits(paras=ps, scored=ss, wt=gw + BEARING, space=space)) / sum(map(len, ss))
    verdict = "balanced" if tex - greedy >= MARGIN else "greedy" if greedy - tex >= MARGIN else "undecided"
    print(f"AZ2 part 1 pages {len(pages)}, breaks {sum(map(len, ss))}")
    print(f"   per-page measure: TeX {tex:.3f}, greedy {greedy:.3f}; single measure TeX {single:.3f}; {verdict}")
    paras, scored, _ = ag3.runs(join=False)
    start = au.starts()
    limit = {}
    for k, p in zip(start, paras, strict=True):
        for x in p:
            limit[k] = max(limit.get(k, 0.0), au.widths(p=[x], gw=gw, c=BEARING).sum() + space * (len(x) - 1))
    wt = gw + BEARING
    hit = total = 0
    for k, p, keep in list(zip(start, paras, scored, strict=True))[1::2]:
        w = np.array([wt[[lp.IDX[c] for c in wd]].sum() for ln in p for wd in ln])
        hit += len(keep & ag3.wrap(w=w, space=space, limit=limit[k], cost=partial(ag3.tex, stretch=STRETCH)))
        total += len(keep)
    base = sum(ay.hits(paras=paras[1::2], scored=scored[1::2], wt=wt, space=space)) / sum(map(len, scored[1::2]))
    print(f"AZ3 part 2 odd paragraphs: per-page measure {hit / total:.3f}; single measure {base:.3f}")
    print(f"   gain {hit / total - base:+.3f}; per-page measure helps {hit / total - base >= HELP}")


if __name__ == "__main__":
    main()
