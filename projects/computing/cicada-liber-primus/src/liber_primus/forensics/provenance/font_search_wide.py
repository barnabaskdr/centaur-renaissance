"""Roadmap #005 addendum: #005.7's font match widened to fonts that put runes on Latin letters. Every ASCII, Latin-1 or
Runic glyph is scaled, thinned or thickened and narrowed; each page rune takes its best glyph by cosine. Primus, a
2020 font drawn after the Liber Primus, is the traced reference.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.provenance.font_search_wide
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from liber_primus.core import gematria as lp
from liber_primus.transcription import image_transcription as d1

FONTS = lp.RAW / "fonts"
EXTRA = (
    Path("/System/Library/Fonts/Apple Symbols.ttf"),
    lp.RAW / "iddqd" / "ttf" / "BabelStoneRunicBeorhtnoth.ttf",
)
CODEPOINTS = [*range(33, 127), *range(161, 256), *range(0x16A0, 0x16F9)]
WEIGHTS = (-3, -2, -1, 0, 1, 2, 3)  # erosion (negative) or dilation radius in pixels at page scale
WIDTHS = (0.6, 0.7, 0.8, 0.9, 1.0)  # horizontal scale applied to every glyph of the font
RUNE_H = 114  # #004.1's median page glyph height; its 5th to 95th percentile is 113-115
WORKERS = 12


def fonts() -> list[Path]:
    """Return the font files found under the font roots plus the extra ones."""
    found = [p for p in FONTS.rglob("*") if p.suffix.lower() in {".ttf", ".otf", ".pfb"}]
    return sorted({*found, *EXTRA})


def _mask(font: ImageFont.FreeTypeFont, *, ch: str) -> np.ndarray | None:
    img = Image.new("L", (700, 700), 0)
    ImageDraw.Draw(img).text((200, 200), ch, fill=255, font=font)
    a = np.asarray(img) > 127
    if a.sum() < 30:
        return None
    ys, xs = np.nonzero(a)
    return a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def glyphs(path: Path) -> dict[str, np.ndarray]:
    """Return each distinct, non-blank glyph scaled to the page rune height."""
    font = ImageFont.truetype(str(path), size=240)
    notdef = _mask(font=font, ch="")
    out, seen = {}, set()
    for cp in CODEPOINTS:
        m = _mask(font=font, ch=chr(cp))
        if m is None or (notdef is not None and m.shape == notdef.shape and (m == notdef).all()):
            continue
        h, w = m.shape
        if h < 0.5 * w:  # dashes, bars and other short marks cannot be a full-height rune
            continue
        img = Image.fromarray(m.astype(np.uint8) * 255).resize(
            (max(1, round(w * RUNE_H / h)), RUNE_H), Image.Resampling.BILINEAR
        )
        s = np.asarray(img) > 127
        key = s.tobytes() + bytes(s.shape)
        if key not in seen:
            seen.add(key)
            out[chr(cp)] = s
    return out


def crop(m: np.ndarray) -> np.ndarray:
    """Return a glyph mask centred and cropped to the square the page glyphs use."""
    side = int(max(RUNE_H * 1.3, *m.shape))
    box = np.zeros((side, side), bool)
    oy, ox = (side - m.shape[0]) // 2, (side - m.shape[1]) // 2
    box[oy : oy + m.shape[0], ox : ox + m.shape[1]] = m
    return (
        np.asarray(
            Image.fromarray(box.astype(np.uint8) * 255).resize((48, 48), Image.Resampling.BILINEAR), float
        ).ravel()
        / 255
    )


def variant(m: np.ndarray, weight: int, width: float) -> np.ndarray:
    """Return a glyph mask narrowed by width and thinned or thickened by weight."""
    if width != 1.0:
        img = Image.fromarray(m.astype(np.uint8) * 255).resize((max(1, round(m.shape[1] * width)), m.shape[0]))
        m = np.asarray(img) > 127
    if weight:
        st = np.ones((2 * abs(weight) + 1,) * 2, bool)
        pad = np.pad(m, abs(weight) + 1)
        m = ndimage.binary_dilation(pad, st) if weight > 0 else ndimage.binary_erosion(pad, st)
        if not m.any():
            return np.zeros(48 * 48)
        ys, xs = np.nonzero(m)
        m = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return crop(m=m)


def centroids() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each rune's normalised page centroid, with #004.1's normalised glyphs and labels."""
    d = np.load(lp.GLYPHS)
    x, y = d1.norm(d["X"]), d["y"]
    return d1.norm(np.array([x[y == c].mean(axis=0) for c in range(lp.N)])), x, y


def match(path: Path) -> tuple:
    """Return the font's best setting: median and minimum best cosine over the 29 runes, and its glyph choices."""
    cent = centroids()[0]
    try:
        gs = glyphs(path=path)
    except OSError as err:
        return path, None, str(err)
    if len(gs) < 10:
        return path, None, f"{len(gs)} usable glyphs"
    names = list(gs)
    best = None
    for weight in WEIGHTS:
        for width in WIDTHS:
            v = d1.norm(np.array([variant(m=gs[n], weight=weight, width=width) for n in names]))
            sim = cent @ v.T
            top = sim.max(axis=1)
            score = (float(np.median(top)), float(top.min()))
            if best is None or score > best[0]:
                pick = "".join(names[j] for j in sim.argmax(axis=1))
                best = (score, weight, width, pick, len(set(pick)), top)
    return path, best, f"{len(gs)} glyphs"


def main() -> None:
    """Score every font glyph against the page rune centroids and print the best fonts."""
    cent, x, y = centroids()
    own = np.einsum("ij,ij->i", x, cent[y])
    near = [float(np.sort(cent[c] @ np.delete(cent, c, axis=0).T)[-1]) for c in range(lp.N)]
    fs = fonts()
    print(f"python {sys.version.split()[0]}; fonts {len(fs)}; page glyphs {len(y)}")
    low = min(np.median(own[y == c]) for c in range(lp.N))
    print(f"page glyphs to own centroid: median {np.median(own):.3f}, lowest per-rune median {low:.3f}")
    print(f"centroid to nearest other rune's centroid: median {np.median(near):.3f}, max {max(near):.3f}")
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for path, best, note in pool.map(match, fs):
            if best is None:
                print(f"   skipped {path.relative_to(lp.RAW) if lp.RAW in path.parents else path}: {note}")
                continue
            rows.append((best, path, note))
    rows.sort(key=lambda r: r[0][0], reverse=True)
    for (score, weight, width, _pick, distinct, top), path, note in rows[:25]:
        name = path.relative_to(FONTS) if FONTS in path.parents else path.name
        worst = ", ".join(f"{lp.RUNES[c]} {top[c]:.2f}" for c in np.argsort(top)[:3])
        print(
            f"{name} ({note}): median {score[0]:.3f}, min {score[1]:.3f}, weight {weight}, width {width}, "
            f"{distinct}/29 distinct glyphs; worst {worst}"
        )
    print(f"fonts ranked: {len(rows)}; median of medians {np.median([r[0][0][0] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
