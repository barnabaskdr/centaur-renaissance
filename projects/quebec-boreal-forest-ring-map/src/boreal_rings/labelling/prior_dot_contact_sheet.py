"""Contact sheet of 2x2 NIR chips with the Figure 4 prior dots, a 1 km grid and 100 px tick labels, for proposals."""

import csv
import json
import sys

from PIL import Image, ImageDraw
from pyproj import Transformer

chips_dir, priors, first, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
log = json.load(open(f"{chips_dir}/chips.json"))[first : first + 4]
dots = list(csv.DictReader(open(priors)))
W = 500
sheet = Image.new("RGB", (2 * W + 10, 2 * (W + 20)), "white")
for k, c in enumerate(log):
    t = c["transform"]
    to = Transformer.from_crs("EPSG:4326", c["crs"], always_xy=True)
    im = Image.open(f"{chips_dir}/{c['chip']}_nir.png").convert("RGB")
    d = ImageDraw.Draw(im)
    for g in range(100, W, 100):
        d.line([(g, 0), (g, W)], fill=(255, 200, 0), width=1)
        d.line([(0, g), (W, g)], fill=(255, 200, 0), width=1)
        d.text((g + 2, 2), str(g), fill=(255, 200, 0))
        d.text((2, g + 2), str(g), fill=(255, 200, 0))
    for r in dots:
        x, y = to.transform(float(r["lon"]), float(r["lat"]))
        px, py = (x - t[2]) / t[0], (y - t[5]) / t[4]
        if 0 <= px < W and 0 <= py < W:
            d.ellipse([px - 3, py - 3, px + 3, py + 3], outline=(255, 0, 255), width=2)
    ox, oy = (k % 2) * (W + 10), (k // 2) * (W + 20)
    sheet.paste(im, (ox, oy + 20))
    ImageDraw.Draw(sheet).text((ox + 4, oy + 4), c["chip"], fill=(0, 0, 0))
sheet.save(out)
