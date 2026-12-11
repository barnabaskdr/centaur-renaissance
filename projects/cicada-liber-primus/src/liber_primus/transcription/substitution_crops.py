"""Render the #004.1 substitution and image-only crops listed in d1_transcribe's output, for checking by eye.
Usage: lab.py run cicada-liber-primus liber_primus.transcription.substitution_crops SRC KINDS OUT
"""

import re
import sys

from PIL import Image, ImageDraw

from liber_primus.core import gematria as lp
from liber_primus.transcription.image_transcription import PAGES


def main():
    """Render the substitution and image-only crops listed in the output file."""
    src, kinds, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    with open(src) as fh:
        rows = [ln for ln in fh if any(ln.startswith(f"   {k} ") for k in kinds) and "box (" in ln]
    sheet = Image.new("L", (12 * 110, ((len(rows) + 11) // 12) * 150), 255)
    draw, cache = ImageDraw.Draw(sheet), {}
    for n, ln in enumerate(rows):
        m = lp.must(
            re.search(r"^   (\w+) image (\d+) line .*image (\S+) master (\S+) box \((\d+), (\d+), (\d+), (\d+)\)", ln)
        )
        kind, pg, iv, mv = m.group(1), m.group(2), m.group(3), m.group(4)
        y0, y1, x0, x1 = map(int, m.groups()[4:])
        im = cache.setdefault(pg, Image.open(PAGES / f"{pg}.jpg").convert("L"))
        g = im.crop((x0 - 30, y0 - 6, x1 + 30, y1 + 6))
        g.thumbnail((105, 125))
        sheet.paste(g, ((n % 12) * 110, (n // 12) * 150))
        draw.text(((n % 12) * 110, (n // 12) * 150 + 128), f"{kind[0]}{pg} i:{iv} m:{mv}", fill=0)
    sheet.save(out)
    print(len(rows))


if __name__ == "__main__":
    sys.exit(main())
