"""Round #177: whether the drawings repeated across pages are stamped copies or vary page to page. Text and red runes
are masked, each page is aligned to its group's first page, and the opened XOR's components are compared with a
noise floor from the page against its own JPEG re-encoding shifted by one pixel; counted differences are cropped.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.provenance.drawing_stamps [OUT]
"""

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from liber_primus.core import gematria as lp

PAGES = lp.RAW / "iddqd" / "liber-primus__images--full"
GLYPHS = lp.GLYPHS
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
PAD, SHIFT, OPEN, MIN_AREA, FLOOR_X = 40, 60, 5, 100, 4
# Mask mode: "box" masks the padded glyph box; "column" masks the text column's full height, for art beside the text.
GROUPS = {
    "A tablet figure": ([6, 7, 8, 9], "box", False),
    "B hooded figures": ([10, 11, 12, 13], "box", False),
    "C lying figure": ([14, 15, 16, 39], "column", False),
    "D crosses": ([17, 18, 19], "box", False),
    "E spiral vines": ([20, 21, 22, 23, 24], "column", False),
    "F branching tree": ([25, 26, 27, 28, 29, 30, 31], "column", True),
    "G insect frame": ([41, 42, 43], "column", False),
    "H mark above text": ([50, 51, 52, 53, 54, 55, 56], "box", False),
    "I leafy vines": (list(range(57, 73)), "column", False),
}
DOTS = [24, 40, 73]


def ink(page: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a page's ink mask (grey below 128, red runes excluded) and its RGB array."""
    rgb = np.asarray(Image.open(PAGES / f"{page:02d}.jpg").convert("RGB")).astype(np.int16)
    grey = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    red = (rgb[..., 0] > 140) & (rgb[..., 1] < 110) & (rgb[..., 0] - rgb[..., 1] > 60)
    return (grey < 128) & ~red, rgb


def text_box(page: int, *, boxes: dict[str, np.ndarray], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return the padded glyph box (rows and columns), widened over any dense ink rows of numbers inside the column."""
    b = boxes.get(f"{page:02d}")
    if b is None:
        b = boxes[f"{page - 1:02d}"]
    r0, r1, c0, c1 = b[:, 0].min() - PAD, b[:, 1].max() + PAD, b[:, 2].min() - PAD, b[:, 3].max() + PAD
    return max(r0, 0), min(r1, shape[0]), max(c0, 0), min(c1, shape[1])


def drawing(page: int, *, mode: str, boxes: dict[str, np.ndarray]) -> np.ndarray:
    """Return a page ink mask with the text and red runes masked out."""
    m, _ = ink(page)
    r0, r1, c0, c1 = text_box(page, boxes=boxes, shape=m.shape)
    if mode == "column":
        m[:, c0:c1] = False
    else:
        m[r0:r1, c0:c1] = False
    return m


def opened(x: np.ndarray) -> np.ndarray:
    """Return a mask after binary opening with the configured structure."""
    return ndimage.binary_opening(x, structure=np.ones((OPEN, OPEN), bool))


def components(x: np.ndarray) -> list[tuple[int, tuple[slice, slice]]]:
    """Return the labelled components of a mask, largest first, with their slices."""
    lab, n = ndimage.label(x)
    if n == 0:
        return []
    areas = ndimage.sum(x, lab, index=np.arange(1, n + 1))
    return sorted(
        ((int(a), s) for a, s in zip(areas, ndimage.find_objects(lab), strict=True)), reverse=True, key=lambda t: t[0]
    )


def align(ref: np.ndarray, *, x: np.ndarray) -> tuple[int, int]:
    """Return the shift (dy, dx) within ±SHIFT maximising ink overlap: coarse at 1/4 scale, then ±4 px at full."""
    a, b = ref[::4, ::4].astype(np.float32), x[::4, ::4].astype(np.float32)
    f = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    s = SHIFT // 4
    best, dy, dx = -1.0, 0, 0
    for y in range(-s, s + 1):
        for z in range(-s, s + 1):
            if f[y, z] > best:
                best, dy, dx = f[y, z], y * 4, z * 4
    best, by, bx = -1, dy, dx
    for y in range(dy - 4, dy + 5):
        for z in range(dx - 4, dx + 5):
            v = int((ref & np.roll(x, (y, z), axis=(0, 1))).sum())
            if v > best:
                best, by, bx = v, y, z
    return by, bx


def floor(page: int, mode: str, boxes: dict[str, np.ndarray]) -> int:
    """Return the noise-floor component count from a page against its shifted JPEG re-encoding."""
    m = drawing(page, mode=mode, boxes=boxes)
    buf = io.BytesIO()
    Image.open(PAGES / f"{page:02d}.jpg").convert("RGB").save(buf, format="JPEG", quality=75)
    rgb = np.asarray(Image.open(buf).convert("RGB")).astype(np.int16)
    grey = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    red = (rgb[..., 0] > 140) & (rgb[..., 1] < 110) & (rgb[..., 0] - rgb[..., 1] > 60)
    re = np.roll((grey < 128) & ~red, (1, 1), axis=(0, 1)) & (m | np.roll(m, (1, 1), axis=(0, 1)))
    c = components(opened(m ^ re))
    return c[0][0] if c else 0


def crop(page: int, ref: int, sl: tuple[slice, slice], shift: tuple[int, int], name: str) -> None:
    """Save a crop of a differing component beside the reference page."""
    _, a = ink(page)
    _, b = ink(ref)
    y0, y1 = max(sl[0].start - 80, 0), min(sl[0].stop + 80, a.shape[0])
    x0, x1 = max(sl[1].start - 80, 0), min(sl[1].stop + 80, a.shape[1])
    b = np.roll(b, (-shift[0], -shift[1]), axis=(0, 1))
    pair = np.concatenate([b[y0:y1, x0:x1], np.full((y1 - y0, 12, 3), 255), a[y0:y1, x0:x1]], axis=1)
    Image.fromarray(pair.clip(0, 255).astype(np.uint8)).save(OUT / f"{name}.png")


def counts(m: np.ndarray) -> dict[str, int]:
    """Return the dot and stroke component counts of a mask by area."""
    lab, n = ndimage.label(m)
    areas = ndimage.sum(m, lab, index=np.arange(1, n + 1)) if n else np.array([])
    return {
        "dots": int(((areas >= 150) & (areas < 6000)).sum()),
        "strokes": int(((areas >= 6000) & (areas < 60000)).sum()),
        "figures": int((areas >= 60000).sum()),
    }


def main() -> None:
    """Align each drawing to its group, count the differing components against the floor and crop them."""
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(GLYPHS)
    boxes = {p: z["box"][z["page"] == p] for p in set(z["page"].tolist())}
    print(
        f"python {sys.version.split()[0]}; pages {len(list(PAGES.glob('*.jpg')))}; open {OPEN}, floor x{FLOOR_X}, min {MIN_AREA}"
    )
    for name, (pages, mode, mirror) in GROUPS.items():
        ref = pages[0]
        rm = drawing(ref, mode=mode, boxes=boxes)
        fl = max(floor(page=p, mode=mode, boxes=boxes) for p in pages)
        cut = max(FLOOR_X * fl, MIN_AREA)
        print(f"group {name}: pages {pages}; noise floor {fl} px, cut {cut} px; reference counts {counts(rm)}")
        for p in pages[1:]:
            m = drawing(p, mode=mode, boxes=boxes)
            tries = [(False, m)] + ([(True, m[:, ::-1])] if mirror else [])
            res = []
            for flip, x in tries:
                dy, dx = align(rm, x=x)
                xs = np.roll(x, (dy, dx), axis=(0, 1))
                diff = components(opened(rm ^ xs))
                res.append((sum(a for a, _ in diff), flip, (dy, dx), diff, xs))
            tot, flip, sh, diff, xs = min(res, key=lambda r: r[0])
            big = [(a, s) for a, s in diff if a >= cut]
            ov = (rm & xs).sum() / max(min(rm.sum(), xs.sum()), 1)
            print(
                f"   page {p}: shift {sh}{' mirrored' if flip else ''}; ink {int(m.sum())} vs {int(rm.sum())}; overlap {ov:.3f}; "
                f"opened XOR {tot} px; components above cut {len(big)} {[a for a, _ in big[:8]]}; counts {counts(m)}"
            )
            if not flip:
                for k, (a, s) in enumerate(big[:6]):
                    crop(page=p, ref=ref, sl=s, shift=sh, name=f"{name[0]}_{p}_{k}_{a}")
    for p in DOTS:
        m, _ = ink(p)
        c = [(a, s) for a, s in components(m) if 1500 <= a <= 20000]
        cen = []
        for a, s in c:
            h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
            if 0.7 < h / w < 1.4 and a > 0.6 * h * w:
                cen.append(((s[0].start + s[0].stop) / 2, (s[1].start + s[1].stop) / 2))
        print(f"dots page {p}: {len(cen)} round blobs; centroids {[(round(y), round(x)) for y, x in sorted(cen)]}")


if __name__ == "__main__":
    main()
