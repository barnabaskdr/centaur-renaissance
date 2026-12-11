"""Coefficient-level check of the Liber Primus pages: re-derive quantised luminance DCT coefficients from the pixels
and the file's own table, then score double-quantisation periodicity, the share of +-1 coefficients and AC
coefficients with |v| >= 2 per page, greyscale against colour pages from 14 on.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.image_files.dct_coefficients
"""

import sys

import numpy as np
from PIL import Image
from PIL.JpegImagePlugin import JpegImageFile
from scipy.fft import dctn

from liber_primus.forensics.image_files.greyscale_pages import IMAGES

ZIGZAG_LOW = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]


def coefficients(path):
    """Re-derive the quantised luminance DCT coefficients of a JPEG page from its pixels and table."""
    im = Image.open(path)
    if not isinstance(im, JpegImageFile):
        raise SystemExit(f"{path}: not a JPEG")
    table = np.array(im.quantization[0], dtype=float)
    if im.mode != "L":
        im.draft("YCbCr", im.size)
    y = np.asarray(im if im.mode == "L" else im.convert("YCbCr").getchannel(0), dtype=float) - 128
    h, w = (y.shape[0] // 8) * 8, (y.shape[1] // 8) * 8
    blocks = y[:h, :w].reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2).reshape(-1, 8, 8)
    d = dctn(blocks, axes=(1, 2), norm="ortho")
    q = _natural(table)
    return d / q, q


def _natural(table):
    zz = sorted(
        ((i, j) for i in range(8) for j in range(8)), key=lambda p: (p[0] + p[1], p[1] if (p[0] + p[1]) % 2 else p[0])
    )
    out = np.zeros((8, 8))
    for k, (i, j) in enumerate(zz):
        out[i, j] = table[k]
    return out


def main():
    """Print per-page off-integer, +-1 share, double-quantisation periodicity and AC counts."""
    print(f"python {sys.version.split()[0]}")
    print("page  mode  off-integer  share|1|  dq-periodicity  AC|v|>=2  (off-integer near 0 means single compression)")
    rows = []
    for f in sorted(IMAGES.glob("*.jpg")):
        if int(f.stem) < 14 or f.stem == "10":
            continue
        c, _ = coefficients(f)
        ac = np.concatenate([c[:, i, j] for i, j in ZIGZAG_LOW])
        off = float(np.mean(np.abs(ac - np.round(ac))))
        r = np.round(ac).astype(int)
        nz = r[r != 0]
        share1 = float(np.mean(np.abs(nz) == 1))
        hist = np.array([np.sum(r == v) for v in range(2, 21)], dtype=float)
        spec = np.abs(np.fft.rfft(hist - hist.mean()))
        period = float(spec[2:].max() / (spec[1:].sum() + 1e-9))
        mode = Image.open(f).mode
        allr = np.round(c).astype(int)
        allr[:, 0, 0] = 0
        cap = int(np.sum(np.abs(allr) >= 2))
        rows.append((mode, off, share1, period, cap))
        print(f"{f.stem:4s}  {mode:4s}  {off:.4f}       {share1:.4f}    {period:.3f}           {cap:8d}")
    for name, sel in (("greyscale", "L"), ("colour", "RGB")):
        a = np.array([r[1:] for r in rows if r[0] == sel])
        print(
            f"{name:9s} n {len(a)}: off-integer mean {a[:, 0].mean():.4f}, share|1| mean {a[:, 1].mean():.4f} "
            f"(sd {a[:, 1].std():.4f}), periodicity mean {a[:, 2].mean():.3f}, AC |v|>=2 median {int(np.median(a[:, 3]))}"
        )


if __name__ == "__main__":
    sys.exit(main())
