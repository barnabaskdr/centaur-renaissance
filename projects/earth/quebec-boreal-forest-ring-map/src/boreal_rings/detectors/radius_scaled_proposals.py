"""Second-pass ring proposals tuned on the author's first 28 views: rim bands scale with radius, peaks are picked per
radius so faint large rings are not suppressed by small dark blobs, and small high-contrast discs (pools) are dropped.

Usage: radius_scaled_proposals.py VIEWS_DIR OUT_JSON DOTS_JSON (list of dots to scan)
"""

import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

src, out, dots = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
RADII = range(20, 82, 6)


def _band(r0: float, *, r1: float, size: int) -> np.ndarray:
    y, x = np.mgrid[-size : size + 1, -size : size + 1]
    d = np.hypot(x, y)
    k = ((d >= r0) & (d < r1)).astype(float)
    return k / k.sum()


def _sectors(g: np.ndarray, *, x: int, y: int, r: int, w: float) -> int:
    agree = 0
    for t in np.linspace(0, 2 * np.pi, 16, endpoint=False):

        def at(rr: float, *, t: float = t) -> float:
            xx, yy = int(x + rr * np.cos(t)), int(y + rr * np.sin(t))
            return g[min(max(yy, 0), g.shape[0] - 1), min(max(xx, 0), g.shape[1] - 1)]

        ring = min(at(r - w / 2), at(r), at(r + w / 2))
        agree += ring < at(r - 2.5 * w) - 0.02 and ring < at(r + 2.5 * w) - 0.02
    return agree


cands = []
for dot in dots:
    g = np.asarray(Image.open(f"{src}/{dot}.png").convert("L")).astype(float) / 255
    found = []
    for r in RADII:
        w = max(6.0, r * 0.18)
        s = int(r + 4 * w)
        ring = fftconvolve(g, _band(r - w / 2, r1=r + w / 2, size=s), mode="same")
        inner = fftconvolve(g, _band(r - 3 * w, r1=r - 1.5 * w, size=s), mode="same")
        outer = fftconvolve(g, _band(r + 1.5 * w, r1=r + 3 * w, size=s), mode="same")
        sc = np.minimum(inner, outer) - ring
        pk = (sc == maximum_filter(sc, size=int(1.5 * r))) & (sc > 0.03)
        for y, x in zip(*np.nonzero(pk), strict=False):
            if min(x, y) < r or max(x, y) > g.shape[0] - r:
                continue
            if r <= 26 and sc[y, x] > 0.17:
                continue
            sec = _sectors(g, x=int(x), y=int(y), r=r, w=w)
            if sec >= 12:
                found.append((int(sec), float(sc[y, x]), int(x), int(y), r))
    found.sort(reverse=True)
    kept = []
    for f in found:
        if all(np.hypot(f[2] - k[2], f[3] - k[3]) > 0.8 * max(f[4], k[4]) for k in kept):
            kept.append(f)
    cands += [{"dot": dot, "x": x, "y": y, "r": r, "score": round(sc, 3), "sectors": sec} for sec, sc, x, y, r in kept]
json.dump(cands, open(out, "w"), indent=0)
print(f"✅ {len(cands)} candidates over {len({c['dot'] for c in cands})} of {len(dots)} views")
