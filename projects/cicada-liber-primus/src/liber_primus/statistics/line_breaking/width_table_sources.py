"""Roadmap #045: which width table set the lines: runic fonts' advances, Latin fonts' advances over the
transliteration, or the drawn widths scaled uniformly against a fixed measure.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.width_table_sources
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont, TTLibError

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.forensics.provenance import font_search_wide as p8

STRETCH = 50
BEARING = 15
INNER = 4
GAP = 21
NAMED = 0.02
NEAR = 0.01
TOP = 5
SCALES = np.round(np.arange(1.0, 1.501, 0.05), 2)
SUPPLEMENTAL = Path("/System/Library/Fonts/Supplemental")
LATIN_FONTS = [
    *(
        SUPPLEMENTAL / f"{n}.ttf"
        for n in (
            "Arial",
            "Arial Narrow",
            "Courier New",
            "Georgia",
            "Tahoma",
            "Times New Roman",
            "Trebuchet MS",
            "Verdana",
        )
    ),
    *(p for p in p8.fonts() if p.name in {"FreeSans.ttf", "FreeSerif.ttf"}),
]


def advances(path: Path, *, strings: list[str]) -> np.ndarray | None:
    """Return each string's summed advance in font units, or None when the font lacks a character."""
    try:
        font = TTFont(str(path), fontNumber=0, lazy=True)
    except (TTLibError, OSError) as err:
        print(f"   skipped {path.name}: {err}")
        return None
    cmap, hmtx = font.getBestCmap(), font["hmtx"]
    if cmap is None or not all(ord(ch) in cmap for s in strings for ch in s):
        return None
    return np.array([sum(hmtx[cmap[ord(ch)]][0] for ch in s) for s in strings], float)


def share(paras: list, scored: list[set[int]], wt: np.ndarray, space: float, limit: float | None = None) -> float:
    """Return the share of scored breaks TeX's rewrap reproduces with rune width table wt."""
    ws = [np.array([wt[[lp.IDX[c] for c in wd]].sum() for ln in p for wd in ln]) for p in paras]
    if limit is None:
        limit = max(sum(wt[[lp.IDX[c] for c in wd]].sum() for wd in x) + space * (len(x) - 1) for p in paras for x in p)
    hit = total = 0
    for w, keep in zip(ws, scored, strict=True):
        hit += len(keep & ag3.wrap(w=w, space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH)))
        total += len(keep)
    return hit / total


def tables(label: str, found: dict[str, np.ndarray], halves, space: float, base: float) -> None:
    """Rank candidate width tables on the even half and print held-out shares."""
    ranked = sorted(((share(*halves[0], wt=wt, space=space), name) for name, wt in found.items()), reverse=True)
    print(f"{label}: fonts {len(found)}; top {TOP} on the even half, with held-out shares:")
    for f, name in ranked[:TOP]:
        print(f"   {name}: even {f:.3f}; held out {share(*halves[1], wt=found[name], space=space):.3f}")
    held = share(*halves[1], wt=found[ranked[0][1]], space=space)
    print(f"   best {ranked[0][1]} held out {held:.3f}; names the layout's metrics {held >= base + NAMED}")


def main() -> None:
    """Compare runic fonts, Latin fonts and uniformly scaled drawn widths."""
    gw, space = ae2.widths(), af1.fit()
    paras, scored, _ = ag3.runs(join=False)
    halves = [(paras[h::2], scored[h::2]) for h in (0, 1)]
    target = float(np.median(gw + BEARING))
    base = share(*halves[1], wt=gw + BEARING, space=space)
    print(f"python {sys.version.split()[0]}; AU1 held out {base:.3f}; target median rune width {target:.1f} px")
    runic = {}
    for path in p8.fonts():
        if path.suffix.lower() == ".pfb":
            continue
        a = advances(path=path, strings=list(lp.RUNES))
        if a is not None and np.median(a) > 0:
            runic[path.name] = a * target / np.median(a)
    tables(label="AX1 runic fonts", found=runic, halves=halves, space=space, base=base)
    latin = {}
    for path in LATIN_FONTS:
        a = advances(path=path, strings=lp.LATIN)
        if a is not None:
            latin[path.name] = a * target / np.median(a)
    tables(label="AX2 Latin fonts over the transliteration", found=latin, halves=halves, space=space, base=base)
    drawn = gw + INNER
    measure = max(
        drawn[[lp.IDX[c] for c in "".join(x)]].sum() - INNER * len(x) + GAP * (len(x) - 1) for p in paras for x in p
    )
    fits = [(share(*halves[0], wt=drawn * s, space=(GAP - INNER) * s, limit=measure), s) for s in SCALES]
    _f, s = max(fits)
    held = share(*halves[1], wt=drawn * s, space=(GAP - INNER) * s, limit=measure)
    print("AX3 even half by scale: " + ", ".join(f"{x} {v:.3f}" for v, x in fits))
    print(f"   best s {s}: held out {held:.3f}; uniform scale explains {held >= base - NEAR}")


if __name__ == "__main__":
    main()
