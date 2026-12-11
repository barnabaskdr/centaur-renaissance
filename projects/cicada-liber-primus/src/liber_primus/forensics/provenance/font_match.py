"""Roadmap #005 addendum: is the LP pages' rune face a published font? Each candidate font's 29 runes are rendered at
the pages' rune height and four stroke weights and compared by cosine with each rune's page centroid. A font counts
as the face if all 29 renders classify to their own rune and its median cosine reaches that of the page glyphs.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.provenance.font_match
"""

import sys
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from liber_primus.core import gematria as lp
from liber_primus.transcription import image_transcription as d1

GLYPHS = lp.GLYPHS
FONTS = {
    "BabelStone Runic": lp.RAW / "fonts" / "babelstone" / "BabelStoneRunic.ttf",
    "BabelStone Runic Ruled": lp.RAW / "fonts" / "babelstone" / "BabelStoneRunicRuled.ttf",
    "BabelStone Runic Beorhtnoth": lp.RAW / "iddqd" / "ttf" / "BabelStoneRunicBeorhtnoth.ttf",
    "Noto Sans Runic": lp.RAW / "fonts" / "NotoSansRunic-Regular.ttf",
    "Quivira": lp.RAW / "fonts" / "Quivira.otf",
    "Unifont 7.0.06": lp.RAW / "fonts" / "unifont-7.0.06.ttf",
    "Apple Symbols": Path("/System/Library/Fonts/Apple Symbols.ttf"),
}
DILATIONS = (0, 1, 2, 3)  # MaxFilter radius in pixels at page scale


def _masks(path: Path, *, size: int, dilation: int) -> list[np.ndarray]:
    font = ImageFont.truetype(str(path), size=size)
    out = []
    for r in lp.RUNES:
        img = Image.new("L", (600, 600), 0)
        ImageDraw.Draw(img).text((150, 150), r, fill=255, font=font)
        if dilation:
            img = img.filter(ImageFilter.MaxFilter(2 * dilation + 1))
        a = np.asarray(img) > 127
        ys, xs = np.nonzero(a)
        out.append(a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
    return out


def render(path: Path, *, rune_h: float, dilation: int) -> np.ndarray | None:
    """Return the 29 runes as #004.1-style 48×48 crops, or None when the font lacks a rune."""
    cmap = TTFont(path, fontNumber=0).getBestCmap()
    if cmap is None or any(ord(r) not in cmap for r in lp.RUNES):
        return None
    probe = _masks(path=path, size=200, dilation=0)
    size = round(200 * rune_h / np.median([m.shape[0] for m in probe]))
    masks = _masks(path=path, size=size, dilation=dilation)
    out = []
    for m in masks:
        side = int(max(rune_h * 1.3, *m.shape))
        box = np.zeros((side, side), bool)
        oy, ox = (side - m.shape[0]) // 2, (side - m.shape[1]) // 2
        box[oy : oy + m.shape[0], ox : ox + m.shape[1]] = m
        out.append(
            np.asarray(Image.fromarray(box.astype(np.uint8) * 255).resize((48, 48), Image.Resampling.BILINEAR), float)
        )
    return np.array(out).reshape(len(lp.RUNES), -1) / 255


def main() -> None:
    """Render each candidate font at four weights and compare it with the page rune centroids."""
    d = np.load(GLYPHS)
    x, y = d1.norm(d["X"]), d["y"]
    rune_h = float(np.median(d["box"][:, 1] - d["box"][:, 0]))
    cent = d1.norm(np.array([x[y == c].mean(axis=0) for c in range(lp.N)]))
    own = np.einsum("ij,ij->i", x, cent[y])
    per_rune = np.array([np.median(own[y == c]) for c in range(lp.N)])
    print(f"python {sys.version.split()[0]}; page glyphs {len(y)}; rune height {rune_h:.0f} px")
    print(f"page glyphs to own centroid: median {np.median(own):.3f}, 5th percentile {np.percentile(own, 5):.3f}")
    for name, path in FONTS.items():
        for dil in DILATIONS:
            r = render(path=path, rune_h=rune_h, dilation=dil)
            if r is None:
                print(f"{name}: lacks a Runic-block rune")
                break
            sim = d1.norm(r) @ cent.T
            mine = np.diag(sim)
            right = int((sim.argmax(axis=1) == np.arange(lp.N)).sum())
            worst = ", ".join(f"{lp.RUNES[c]} {mine[c]:.2f}" for c in np.argsort(mine - per_rune)[:3])
            face = right == lp.N and np.median(mine) >= np.median(own)
            print(
                f"{name} dilation {dil}: own-rune cosine median {np.median(mine):.3f}, classified {right}/{lp.N}; "
                f"furthest {worst}{'; MATCHES the face' if face else ''}"
            )


if __name__ == "__main__":
    main()
