"""Tile zoom crops of listed rings from the smoothed lidar views: ring_zoom_crops.py ITEMS_JSON OUT_PREFIX ([[dot, x, y,
r], ...])."""

import json
import sys

from PIL import Image, ImageDraw

items, prefix = json.load(open(sys.argv[1])), sys.argv[2]
C = 220
for k in range(0, len(items), 16):
    sheet = Image.new("RGB", (4 * C + 12, 4 * C + 12), "red")
    d = ImageDraw.Draw(sheet)
    for j, (dot, x, y, r) in enumerate(items[k : k + 16]):
        im = Image.open(f"data/lidar-h/{dot}.png").convert("RGB")
        half = max(3 * r, 90)
        crop = im.crop((x - half, y - half, x + half, y + half)).resize((C, C))
        rr = r * C / (2 * half)
        ImageDraw.Draw(crop).ellipse(
            [C / 2 - rr - 6, C / 2 - rr - 6, C / 2 + rr + 6, C / 2 + rr + 6], outline=(0, 200, 255)
        )
        x0, y0 = (j % 4) * (C + 4), (j // 4) * (C + 4)
        sheet.paste(crop, (x0, y0))
        d.rectangle([x0, y0, x0 + 34, y0 + 14], fill="yellow")
        d.text((x0 + 2, y0 + 1), str(k + j), fill="black")
    sheet.save(f"{prefix}{k // 16:03d}.png")
