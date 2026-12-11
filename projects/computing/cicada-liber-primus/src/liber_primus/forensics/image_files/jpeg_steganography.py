"""Roadmap #016.8 and #016.10: steganography in the LP page JPEGs beyond OutGuess (bytes after the image's end marker,
the chi-square attack on luminance DCT pairs with a planted JSteg control, DCT LSB balance against LP1's pages), and
each page's pixel size and density against standard paper sizes.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.image_files.jpeg_steganography
"""

import sys

import jpeglib
import numpy as np
from PIL import Image
from scipy.stats import chi2

from liber_primus.transcription import image_transcription as d1

LP1 = range(17)  # images 00-16 are LP1's pages, 17-74 the 58 LP2 pages
PAPER_MM = {
    "A4": (210, 297),
    "A5": (148, 210),
    "Letter": (215.9, 279.4),
    "Legal": (215.9, 355.6),
    "6x9 in": (152.4, 228.6),
}
DPI = (72, 96, 100, 150, 200, 300, 400, 600)


def scan_end(b: bytes) -> int:
    """Return the offset just past the first image's end-of-image marker, walking segments and entropy-coded scans."""
    i = 2
    while i < len(b) - 1:
        if b[i] != 0xFF:
            i += 1
            continue
        m = b[i + 1]
        if m == 0xD9:
            return i + 2
        if m in (0x01, 0xFF) or 0xD0 <= m <= 0xD7:
            i += 1 if m == 0xFF else 2
            continue
        seg = int.from_bytes(b[i + 2 : i + 4], "big")
        i += 2 + seg
        if m == 0xDA:
            while i < len(b) - 1 and not (b[i] == 0xFF and b[i + 1] not in (0x00, *range(0xD0, 0xD8))):
                i += 1
    return len(b)


def chi_attack(v: np.ndarray) -> float:
    """Return the chi-square attack's embedding probability over AC values outside 0 and 1, as JSteg leaves them."""
    v = v[(v != 0) & (v != 1)]
    h = np.bincount(v - v.min(), minlength=2)
    lo = v.min()
    obs, exp = [], []
    for k in range(lo + (lo % 2), v.max(), 2):
        a, b = h[k - lo], h[k + 1 - lo] if k + 1 - lo < len(h) else 0
        if a + b > 4:
            obs.append(a)
            exp.append((a + b) / 2)
    obs, exp = np.array(obs), np.array(exp)
    stat = float(((obs - exp) ** 2 / exp).sum())
    return float(1 - chi2.cdf(stat, len(obs) - 1))


def ac(path: str) -> np.ndarray:
    """Return the AC luminance DCT coefficients of a JPEG as one array."""
    y = jpeglib.read_dct(path).Y.astype(int)
    m = np.ones((8, 8), bool)
    m[0, 0] = False
    return y[:, :, m].ravel()


def jsteg(v: np.ndarray, *, rng: np.random.Generator) -> np.ndarray:
    """Embed random bits in the LSBs of the coefficients other than 0 and 1, as JSteg does."""
    out = v.copy()
    ok = (out != 0) & (out != 1)
    bits = rng.integers(0, 2, ok.sum())
    out[ok] = (out[ok] & ~1) | bits
    return out


def paper_fit(w: int, *, h: int) -> str:
    """Return the standard paper size and density that best fits a pixel size."""
    best = (1e9, "")
    for name, (pw, ph) in PAPER_MM.items():
        for d in DPI:
            ew, eh = pw / 25.4 * d, ph / 25.4 * d
            err = max(abs(w - ew) / ew, abs(h - eh) / eh)
            if err < best[0]:
                best = (err, f"{name} at {d} dpi ({err:.1%} off)")
    return best[1]


def main() -> None:
    """Run the chi-square attack with its planted control, the LSB balance and the paper-size fit."""
    rng = np.random.default_rng(3301)
    paths = sorted(d1.PAGES.glob("*.jpg"))
    alpha = 0.05 / len(paths)
    print(f"python {sys.version.split()[0]}; pages {len(paths)}; detection at embedding probability > {1 - alpha:.5f}")
    ctrl = chi_attack(jsteg(v=ac(str(paths[40])), rng=rng))
    print(
        f"U8 planted JSteg control on {paths[40].name}: embedding probability {ctrl:.5f}; detected {ctrl > 1 - alpha}"
    )
    lsb = {}
    for p in paths:
        b = p.read_bytes()
        end = scan_end(b)
        v = ac(str(p))
        nz = v[np.abs(v) > 1]
        lsb[p.stem] = float((nz % 2).mean())
        pe = chi_attack(v)
        with Image.open(p) as im:
            w, h = im.size
            dens = im.info.get("dpi", "none")
        print(
            f"   {p.name}: {len(b)} bytes, {len(b) - end} after end marker; chi-square embedding {pe:.4f}"
            f"{' DETECTED' if pe > 1 - alpha else ''}; odd share {lsb[p.stem]:.4f}; {w}x{h}, density {dens}; "
            f"{paper_fit(w=w, h=h)}"
        )
    ref = np.array([lsb[f"{i:02d}"] for i in LP1])
    lp2 = np.array([x for k, x in lsb.items() if int(k) not in LP1])
    print(
        f"U8c odd share of |AC| > 1: LP1 {ref.mean():.4f} (sd {ref.std():.4f}); LP2 {lp2.mean():.4f} (sd {lp2.std():.4f}); "
        f"LP2 pages beyond LP1's range {int(((lp2 < ref.min()) | (lp2 > ref.max())).sum())}"
    )


if __name__ == "__main__":
    main()
