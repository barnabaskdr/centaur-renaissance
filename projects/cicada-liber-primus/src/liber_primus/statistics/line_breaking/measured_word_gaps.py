"""Roadmap #044: the within-word and word gaps measured on the page images against #042.1's 15 px bearing, a Latin
letter count as the bearing's stand-in, and per-rune advances measured from the images in the rewrap.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.measured_word_gaps
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.forensics.page_geometry import proportional_face_widths as ab4
from liber_primus.statistics.line_breaking import advance_width_fit as av

SPLIT = 12
WIDEST = 30
BEARING = 15
TOLERANCE = 5
EXTRA = (0, 5, 10, 15, 20, 25, 30)
HOLD = 0.01
BEAT = 0.03
HELP = 0.02


def gaps() -> tuple[np.ndarray, np.ndarray]:
    """Return each horizontal ink gap between adjacent glyphs on an image line, and the rune of the left glyph."""
    d = np.load(lp.GLYPHS)
    out, left = [], []
    for p in sorted(set(d["page"])):
        on = d["page"] == p
        b, y = d["box"][on], d["y"][on]
        for idx in ab4.lines(b):
            order = idx[np.argsort(b[idx, 2])]
            out += list(b[order[1:], 2] - b[order[:-1], 3])
            left += list(y[order[:-1]])
    return np.array(out), np.array(left)


def main() -> None:
    """Compare the measured gaps with the 15 px bearing, a Latin count and per-rune advances."""
    gw, space = ae2.widths(), af1.fit()
    paras, scored, _ = ag3.runs(join=False)
    odd, so = paras[1::2], scored[1::2]
    even, se = paras[0::2], scored[0::2]
    g, left = gaps()
    within = (g >= 0) & (g < SPLIT)
    word = (g >= SPLIT) & (g <= WIDEST)
    inner = float(np.median(g[within]))
    print(f"python {sys.version.split()[0]}; image gaps {len(g)}; split {SPLIT} px")
    print(
        f"AW1 within-word gaps {within.sum()}: median {inner:.1f} px; "
        f"word gaps {word.sum()}: median {np.median(g[word]):.1f} px"
    )
    physical = abs(inner - BEARING) <= TOLERANCE
    print(f"   AU1's {BEARING} px bearing is the rendered spacing {physical}")
    base = av.share(paras=odd, scored=so, gw=gw, space=space, c=BEARING)
    print(f"   AU1 held out (ink + {BEARING} px per rune): {base:.3f}")
    if not physical:
        extra = np.array([len(x) - 1 for x in lp.LATIN])
        fits = [(av.share(paras=even, scored=se, gw=gw + inner + h * extra, space=space, c=0), h) for h in EXTRA]
        _f, h = max(fits)
        held = av.share(paras=odd, scored=so, gw=gw + inner + h * extra, space=space, c=0)
        alone = av.share(paras=odd, scored=so, gw=gw + inner, space=space, c=0)
        print("AW2 fitting half by h: " + ", ".join(f"{x} px {s:.3f}" for s, x in fits))
        print(f"   best h {h}: held out {held:.3f}; gap alone (h 0) {alone:.3f}")
        latin = h > 0 and held >= base - HOLD and held - alone >= BEAT
        print(f"   Latin letters explain the bearing {latin}")
    else:
        print("AW2 not run: AW1 found the bearing physical")
    follow = np.array([np.median(g[within & (left == r)]) for r in range(lp.N)])
    measured = av.share(paras=odd, scored=so, gw=gw + follow, space=space, c=0)
    print(f"AW3 per-rune following gap {follow.min():.1f}-{follow.max():.1f} px; held out {measured:.3f}")
    print(f"   gain over AU1 {measured - base:+.3f}; measured advances help {measured - base >= HELP}")


if __name__ == "__main__":
    main()
