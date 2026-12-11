"""2x2 review sheets of whole smoothed lidar views (600 px each) with each view's top candidates as numbered thin
circles, for picking rings by number: candidate_number_sheets.py CANDS_JSON DOTS_JSON OUT_DIR TOP_K."""

import json
import os
import sys

from PIL import Image, ImageDraw

cands, dots, out, top = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3], int(sys.argv[4])
os.makedirs(out, exist_ok=True)
by: dict[str, list[dict]] = {}
for c in cands:
    by.setdefault(c["dot"], []).append(c)
picked = {}
S, F = 600, 0.6
for k in range(0, len(dots), 4):
    sheet = Image.new("RGB", (2 * S + 6, 2 * S + 6), "red")
    for j, dot in enumerate(dots[k : k + 4]):
        im = Image.open(f"data/lidar-h/{dot}.png").convert("RGB").resize((S, S))
        d = ImageDraw.Draw(im)
        cs = sorted(by.get(dot, []), key=lambda c: (c["sectors"] >= 15, c["score"]), reverse=True)[:top]
        picked[dot] = cs
        for i, c in enumerate(cs):
            x, y, r = c["x"] * F, c["y"] * F, c["r"] * F
            d.ellipse([x - r, y - r, x + r, y + r], outline=(0, 190, 255))
            d.text((x + r * 0.7, y - r - 2), str(i), fill=(255, 0, 0))
        d.rectangle([0, 0, 40, 13], fill="yellow")
        d.text((2, 1), dot, fill="black")
        sheet.paste(im, ((j % 2) * (S + 6), (j // 2) * (S + 6)))
    sheet.save(f"{out}/v{k // 4:03d}.png")
json.dump(picked, open(f"{out}/picked.json", "w"), indent=0)
print(f"✅ {len(dots)} views on {(len(dots) + 3) // 4} sheets")
