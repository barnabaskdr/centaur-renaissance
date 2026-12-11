"""Roadmap #015.9: where each page's rune block sits. From #004.1's glyph boxes, each page's left, right, top and
bottom extent and the block's horizontal offset from the page centre, so margins that encode numbers would show as
spread beyond typesetting noise.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.page_geometry.page_margins
"""

import numpy as np
from PIL import Image

from liber_primus.core import gematria as lp
from liber_primus.transcription import image_transcription as d1


def main() -> None:
    """Print each page rune block extents and its offset from the page centre."""
    d = np.load(lp.GLYPHS)
    rows = []
    for p in sorted(set(d["page"])):
        b = d["box"][d["page"] == p]
        w = Image.open(d1.PAGES / f"{p}.jpg").size[0]
        left, right, top, bottom = b[:, 2].min(), b[:, 3].max(), b[:, 0].min(), b[:, 1].max()
        rows.append((p, left, w - right, top, bottom, (left + right) / 2 - w / 2))
    a = np.array([r[1:] for r in rows], float)
    for name, col in zip(("left margin", "right margin", "top", "bottom", "centre offset"), a.T, strict=True):
        print(
            f"{name}: median {np.median(col):.0f}, IQR {np.percentile(col, 25):.0f}-{np.percentile(col, 75):.0f}, "
            f"min {col.min():.0f}, max {col.max():.0f}"
        )
    for r in rows:
        print(f"   page {r[0]}: left {r[1]}, right {r[2]}, top {r[3]}, bottom {r[4]}, centre offset {r[5]:+.0f}")


if __name__ == "__main__":
    main()
