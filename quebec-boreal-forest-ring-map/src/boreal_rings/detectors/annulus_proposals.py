"""Propose ring candidates on the smoothed lidar views (dark = open canopy): a thin dark annulus with lighter canopy
on both sides, scored by contrast and by how many of 16 sectors agree. Writes candidates.json and zoom crops
tiled 4x4 for Claude's yes/no pass.
Usage: annulus_proposals.py VIEWS_DIR OUTDIR MIN_SECTORS
"""

import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

src, out, MIN_SECTORS = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)
RADII = range(22, 76, 6)  # px at 2.5 m/px: 110-370 m diameter


def _band(r0: float, *, r1: float, size: int) -> np.ndarray:
    y, x = np.mgrid[-size : size + 1, -size : size + 1]
    d = np.hypot(x, y)
    k = ((d >= r0) & (d < r1)).astype(float)
    return k / k.sum()


def _sectors(g: np.ndarray, *, x: int, y: int, r: int) -> int:
    agree = 0
    for t in np.linspace(0, 2 * np.pi, 16, endpoint=False):

        def at(rr: float, *, t: float = t) -> float:
            xx, yy = int(x + rr * np.cos(t)), int(y + rr * np.sin(t))
            return g[min(max(yy, 0), g.shape[0] - 1), min(max(xx, 0), g.shape[1] - 1)]

        ring = min(at(r - 3), at(r), at(r + 3))
        agree += ring < at(r - 12) - 0.03 and ring < at(r + 12) - 0.03
    return agree


cands: list[dict] = []
for p in sorted(glob.glob(f"{src}/d*.png")):
    dot = os.path.basename(p)[:-4]
    g = np.asarray(Image.open(p).convert("L")).astype(float) / 255
    best = np.full(g.shape, -1.0)
    rad = np.zeros(g.shape, int)
    for r in RADII:
        s = r + 16
        ring = fftconvolve(g, _band(r - 4, r1=r + 4, size=s), mode="same")
        inner = fftconvolve(g, _band(r - 16, r1=r - 8, size=s), mode="same")
        outer = fftconvolve(g, _band(r + 8, r1=r + 16, size=s), mode="same")
        sc = np.minimum(inner, outer) - ring
        upd = sc > best
        best[upd], rad[upd] = sc[upd], r
    peaks = (best == maximum_filter(best, size=50)) & (best > 0.04)
    ys, xs = np.nonzero(peaks)
    for y, x in sorted(zip(ys, xs, strict=False), key=lambda q: -best[q])[:15]:
        if min(x, y) < 40 or max(x, y) > g.shape[0] - 40:
            continue
        r = int(rad[y, x])
        sec = _sectors(g, x=int(x), y=int(y), r=r)
        if sec >= MIN_SECTORS:
            cands.append(
                {
                    "dot": dot,
                    "x": int(x),
                    "y": int(y),
                    "r": r,
                    "score": round(float(best[y, x]), 3),
                    "sectors": int(sec),
                }
            )
json.dump(cands, open(f"{out}/candidates.json", "w"), indent=0)
C = 220
for k in range(0, len(cands), 16):
    sheet = Image.new("RGB", (4 * C + 12, 4 * C + 12), "red")
    d = ImageDraw.Draw(sheet)
    for j, c in enumerate(cands[k : k + 16]):
        im = Image.open(f"{src}/{c['dot']}.png").convert("RGB")
        half = max(3 * c["r"], 90)
        crop = im.crop((c["x"] - half, c["y"] - half, c["x"] + half, c["y"] + half)).resize((C, C))
        cd = ImageDraw.Draw(crop)
        rr = c["r"] * C / (2 * half)
        cd.ellipse([C / 2 - rr - 6, C / 2 - rr - 6, C / 2 + rr + 6, C / 2 + rr + 6], outline=(0, 200, 255))
        x0, y0 = (j % 4) * (C + 4), (j // 4) * (C + 4)
        sheet.paste(crop, (x0, y0))
        d.rectangle([x0, y0, x0 + 34, y0 + 14], fill="yellow")
        d.text((x0 + 2, y0 + 1), str(k + j), fill="black")
    sheet.save(f"{out}/cand{k // 16:03d}.png")
print(f"✅ {len(cands)} candidates over {len({c['dot'] for c in cands})} views")
