"""The community's 'abnormally large greyscale pages' lead: per Liber Primus page image, colour mode, JPEG luminance
quantisation, file bytes per pixel and grey-ness, to see which pages differ and whether size tracks visible content.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.image_files.greyscale_pages
"""

import io
import sys

import numpy as np
from PIL import Image

from liber_primus.core import gematria as lp

IMAGES = lp.RAW / "iddqd" / "liber-primus__images--full"


def main():
    """Print per-page mode, size, bytes per pixel, chroma spread and re-encoding ratios."""
    print(f"python {sys.version.split()[0]}; images {len(list(IMAGES.glob('*.jpg')))}")
    print(
        "page  mode  size      bytes  bpp    q0-sum  chroma-spread  edge-energy  bpp/edge  re-encoded  original/re-encoded"
    )
    rows = []
    for f in sorted(IMAGES.glob("*.jpg")):
        im = Image.open(f)
        q = getattr(im, "quantization", {}) or {}
        a = np.asarray(im.convert("RGB"), dtype=float)
        spread = float(np.mean(a.max(axis=2) - a.min(axis=2)))
        g = a.mean(axis=2)
        edge = float(np.mean(np.abs(np.diff(g, axis=0))) + np.mean(np.abs(np.diff(g, axis=1))))
        bpp = f.stat().st_size * 8 / (im.width * im.height)
        # Same tables and chroma subsampling, standard Huffman: surplus bytes beyond this point to added or hidden data.
        buf = io.BytesIO()
        im.save(buf, format="JPEG", qtables=q, subsampling="keep")
        rows.append(
            (
                f.stem,
                im.mode,
                f"{im.width}x{im.height}",
                f.stat().st_size,
                bpp,
                sum(q.get(0, [])),
                spread,
                edge,
                buf.tell(),
            )
        )
    for r in rows:
        print(
            f"{r[0]:4s}  {r[1]:4s}  {r[2]:9s} {r[3]:7d}  {r[4]:.3f}  {r[5]:6d}  {r[6]:12.2f}  {r[7]:11.2f}  {r[4] / r[7]:.4f}  {r[8]:9d}  {r[3] / r[8]:.3f}"
        )
    rec = np.array([r[3] / r[8] for r in rows])
    print(
        f"original/re-encoded: median {np.median(rec):.3f}; greyscale-mode median {np.median(rec[[r[1] == 'L' for r in rows]]):.3f}; "
        f"colour-mode median {np.median(rec[[r[1] != 'L' for r in rows]]):.3f}; pages above 1.10: "
        f"{[r[0] for r in rows if r[3] / r[8] > 1.10]}"
    )
    ratio = np.array([r[4] / r[7] for r in rows])
    grey = np.array([r[1] == "L" for r in rows])
    print(
        f"bpp/edge: greyscale-mode mean {ratio[grey].mean() if grey.any() else float('nan'):.4f} (n {grey.sum()}), "
        f"colour-mode mean {ratio[~grey].mean():.4f} (n {(~grey).sum()})"
    )


if __name__ == "__main__":
    sys.exit(main())
