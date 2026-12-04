"""Turn Quebec lidar canopy-height WMS tiles (colour ramp: white open, grey to orange to pink taller) into a smoothed
canopy proxy where ring annuli read as dark circles, and tile them into labelled 3x3 contact sheets.
"""

import glob
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{src}/[dntufs]*.png"))
tiles = []
for n in names:
    a = np.asarray(Image.open(f"{src}/{n}.png").convert("RGBA")).astype(float)
    rgb = a[..., :3]
    h = np.clip(1 - rgb.mean(-1) / 255 + (rgb.max(-1) - rgb.min(-1)) / 255, 0, 1.5)
    h[a[..., 3] < 10] = 0
    if h.max() == 0:
        continue
    g = np.asarray(Image.fromarray((h / 1.5 * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))).astype(float)
    lo, hi = np.percentile(g, [2, 98])
    im = Image.fromarray((np.clip((g - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)).convert("RGB")
    im.save(f"{out}/{n}.png")
    tiles.append((n, im))
S = 400
for k in range(0, len(tiles), 9):
    sheet = Image.new("RGB", (3 * S + 8, 3 * S + 8), "red")
    d = ImageDraw.Draw(sheet)
    for j, (n, im) in enumerate(tiles[k : k + 9]):
        x, y = (j % 3) * (S + 4), (j // 3) * (S + 4)
        sheet.paste(im.resize((S, S), Image.Resampling.LANCZOS), (x, y))
        d.rectangle([x, y, x + 52, y + 16], fill="yellow")
        d.text((x + 3, y + 2), n, fill="black")
    sheet.save(f"{out}/sheet{k // 9:02d}.png")
print(f"✅ {len(tiles)} of {len(names)} views have lidar")
