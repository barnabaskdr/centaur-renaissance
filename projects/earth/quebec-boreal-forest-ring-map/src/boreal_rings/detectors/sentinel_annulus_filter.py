"""Annulus matched filter on a Sentinel-2 NIR chip: for each radius, mean on a 2-px ring minus the mean of the disc
inside and a band outside, z-scored against the whole map; report peaks and draw them. Thresholds set before looking."""

import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage.feature import peak_local_max

nir = np.load(sys.argv[1]).astype(float)
out = sys.argv[2]
t0 = time.time()
hp = nir - ndi.gaussian_filter(nir, 40)  # remove kilometre-scale background
hp = np.clip(hp, *np.percentile(hp, [1, 99]))
best = np.full(hp.shape, -np.inf)
bestr = np.zeros(hp.shape, int)
for r in range(12, 61, 3):  # radii 120-600 m at 10 m pixels
    yy, xx = np.mgrid[-r - 8 : r + 9, -r - 8 : r + 9]
    d = np.hypot(yy, xx)
    ring = (np.abs(d - r) <= 1.5).astype(float)
    inner = (d < r - 4).astype(float)
    outer = ((d > r + 4) & (d <= r + 8)).astype(float)
    k = ring / ring.sum() - 0.5 * inner / inner.sum() - 0.5 * outer / outer.sum()
    resp = fftconvolve(hp, k[::-1, ::-1], mode="same")
    for sign in (1, -1):
        z = sign * resp
        z = (z - np.median(z)) / (1.4826 * np.median(np.abs(z - np.median(z))))
        m = z > best
        best[m] = z[m]
        bestr[m] = r * sign
pk = peak_local_max(best, min_distance=15, threshold_abs=6.0)
print(f"filter s {time.time() - t0:.1f}; peaks z>6: {len(pk)}")
img = Image.fromarray(((hp - hp.min()) / np.ptp(hp) * 255).astype(np.uint8)).convert("RGB")
dr = ImageDraw.Draw(img)
for y, x in pk:
    r = abs(bestr[y, x])
    dr.ellipse([x - r, y - r, x + r, y + r], outline=(255, 0, 0) if bestr[y, x] > 0 else (0, 160, 255))
    print(f"peak y={y} x={x} r_px={bestr[y, x]} z={best[y, x]:.1f}")
img.save(out)
