"""Roadmap #018.1: the book as a print layout. From #004.1's glyph boxes, whether the left margin alternates between
odd and even page images as a bound book's gutter does, the rune height and line pitch in points at 400 dpi, and
which LP1 images lack a JFIF density.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.page_geometry.print_layout
"""

import numpy as np
from PIL import Image
from scipy.stats import mannwhitneyu

from liber_primus.core import gematria as lp
from liber_primus.forensics.image_files import jpeg_steganography as u8
from liber_primus.transcription import image_transcription as d1

DPI = 400


def image_segments() -> list[int]:
    """Return each master page's segment; image n is master page n, as #004.1's line matching assumes."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    out = []
    for s, seg in enumerate(body.split("$")[:-1]):
        out += [s] * len(seg.split("%"))
    return out


def line_centres(b: np.ndarray) -> list[float]:
    """Group glyph boxes into text lines and return the line centres."""
    mid = np.sort((b[:, 0] + b[:, 1]) / 2)
    gap = 0.6 * float(np.median(b[:, 1] - b[:, 0]))
    rows, cur = [], [mid[0]]
    for m in mid[1:]:
        if m - np.mean(cur) > gap:
            rows.append(float(np.mean(cur)))
            cur = []
        cur.append(m)
    return [*rows, float(np.mean(cur))]


def main() -> None:
    """Print the odd-even margin test, rune height and line pitch in points and the missing densities."""
    d = np.load(lp.GLYPHS)
    left, pitch, height = {}, [], []
    for p in sorted(set(d["page"])):
        b = d["box"][d["page"] == p]
        left[int(p)] = int(b[:, 2].min())
        height += list(b[:, 1] - b[:, 0])
        pitch += list(np.diff(line_centres(b)))
    odd = [v for k, v in left.items() if k % 2]
    even = [v for k, v in left.items() if not k % 2]
    p = mannwhitneyu(odd, even).pvalue
    diff = float(np.median(odd) - np.median(even))
    print(
        f"W1a left margin: odd images median {np.median(odd):.0f} px ({len(odd)}), even {np.median(even):.0f} px "
        f"({len(even)}); Mann-Whitney p {p:.3f}; alternates {p < 0.05 and abs(diff) > 10}"
    )
    pitch = np.array(pitch)
    pitch = pitch[pitch < 2 * np.median(pitch)]  # a blank line between paragraphs doubles the gap
    for name, v in (("rune height", np.array(height)), ("line pitch", pitch)):
        pt = float(np.median(v)) * 72 / DPI
        print(
            f"W1b {name}: median {np.median(v):.1f} px, IQR {np.percentile(v, 25):.0f}-{np.percentile(v, 75):.0f}; "
            f"{pt:.2f} pt at {DPI} dpi (nearest half point {round(pt * 2) / 2:g})"
        )
    segs = image_segments()
    print("W1c LP1 images: JFIF density and bytes after the end marker")
    for path in sorted(d1.PAGES.glob("*.jpg")):
        n = int(path.stem)
        if n not in u8.LP1:
            continue
        with Image.open(path) as im:
            dens = im.info.get("dpi")
        b = path.read_bytes()
        tail = len(b) - u8.scan_end(b)
        print(f"   image {path.stem}: segment {segs[n]}, density {dens or 'none'}, bytes after end marker {tail}")


if __name__ == "__main__":
    main()
