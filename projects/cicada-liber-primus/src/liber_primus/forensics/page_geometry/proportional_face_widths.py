"""Roadmap #023.4: whether the pages were set in a proportional rune face and justified to a pixel width, from #004.1's
glyph boxes: the spread of median glyph width between runes against within, and full lines' pixel extent.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.page_geometry.proportional_face_widths
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.page_geometry.print_layout import line_centres


def lines(b: np.ndarray) -> list[np.ndarray]:
    """Return the box indices of each line on one page, top to bottom, by nearest line centre."""
    centres = np.array(line_centres(b))
    mid = (b[:, 0] + b[:, 1]) / 2
    which = np.argmin(np.abs(mid[:, None] - centres[None, :]), axis=1)
    return [np.nonzero(which == n)[0] for n in range(len(centres))]


def main() -> None:
    """Print the between-rune and within-rune glyph width spread and the pixel extent of full lines."""
    d = np.load(lp.GLYPHS)
    box, y, page = d["box"], d["y"], d["page"]
    width = box[:, 3] - box[:, 2]
    med = np.array([np.median(width[y == r]) for r in range(lp.N) if (y == r).sum() >= 5])
    within = np.median([width[y == r].std() for r in range(lp.N) if (y == r).sum() >= 5])
    print(f"python {sys.version.split()[0]}; glyphs {len(y)}; pages {len(set(page))}")
    print(
        f"AB4a median glyph width by rune {med.min():.0f}-{med.max():.0f} px; between-rune sd {med.std():.1f}, "
        f"within-rune sd {within:.1f}; ratio {med.std() / within:.2f}; proportional {med.std() / within > 2}"
    )
    extents, counts = [], []
    for p in sorted(set(page)):
        b = box[page == p]
        ls = lines(b)
        for idx in ls[:-1]:
            if len(idx) >= 10:
                extents.append(int(b[idx, 3].max() - b[idx, 2].min()))
                counts.append(len(idx))
    e, n = np.array(extents), np.array(counts)
    glyph = float(np.median(width))
    full = e >= np.percentile(e, 25)
    print(
        f"AB4b lines not last on their page with 10+ glyphs ({len(e)}): extent median {np.median(e):.0f} px, sd "
        f"{e.std():.1f}; on the upper three quarters ({full.sum()}) sd {e[full].std():.1f}; median glyph {glyph:.0f} px"
    )
    print(
        f"   glyphs per line sd {n.std():.2f}; justified {e.std() < glyph and n.std() >= 1.5}; "
        f"correlation extent, glyph count {np.corrcoef(e, n)[0, 1]:+.3f}"
    )


if __name__ == "__main__":
    main()
