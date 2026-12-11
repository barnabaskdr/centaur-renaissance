"""Digitise Open File 3708 Figure 5 (page 36, 300 dpi render) into ring-site dots with lon/lat, plus a check overlay.

A dot is an air photo holding a ring (about a 10 km footprint). No one projection fits the figure to under 20 km,
so pixels map to lon/lat by an affine fit on the six town squares nearest Ontario's lidar (OSM, 2026-11-22).
"""

import csv
import math
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from skimage.feature import peak_local_max
from skimage.morphology import disk, opening

# Town square centre on the render (x, y), then its OSM point (lat, lon).
TOWNS = {
    "Longlac": ((1372, 2292), (49.7782, -86.5394)),
    "Hearst": ((1396, 2032), (49.6907, -83.6664)),
    "Cochrane": ((1494, 1824), (49.0667, -81.0173)),
    "Timmins": ((1579, 1859), (48.4775, -81.3304)),
    "Rouyn-Noranda": ((1624, 1649), (48.2421, -79.0205)),
    "Matagami": ((1395, 1549), (49.7576, -77.6300)),
}
KM_LAT = 111.32
COS49 = math.cos(math.radians(49))


def main(src: str, out: str, overlay: str) -> None:
    """Digitise the figure's dots to lon/lat and draw the check overlay."""
    g = np.asarray(Image.open(src).convert("L"))
    dark = g < 120
    dark[:, 1800:] = 0  # caption
    squares = nd.binary_opening(dark, np.ones((13, 13), bool))
    o = opening(dark & ~nd.binary_dilation(squares, iterations=4), disk(3))
    lab, n = nd.label(o)
    area = nd.sum(o, lab, range(1, n + 1))
    # The band's outline survives the opening as a few large blobs; dots fused to it are lost with it.
    o &= ~np.isin(lab, 1 + np.flatnonzero(area > 600))
    pk = peak_local_max(nd.distance_transform_edt(o), min_distance=6, threshold_abs=3.5, exclude_border=False)

    pix = np.array([(x, y, 1.0) for (x, y), _ in TOWNS.values()])
    km = np.array([((lon + 82) * COS49 * KM_LAT, (lat - 49) * KM_LAT) for _, (lat, lon) in TOWNS.values()])
    A, *_ = np.linalg.lstsq(pix, km, rcond=None)
    for town, (dx, dy) in zip(TOWNS, pix @ A - km, strict=True):
        print(f"  {town}: residual {math.hypot(dx, dy):.1f} km")

    rows, on = [], 0
    for i, (y, x) in enumerate(sorted(pk.tolist())):
        ex, ny = np.array([x, y, 1.0]) @ A
        lat, lon = round(49 + ny / KM_LAT, 4), round(-82 + ex / (COS49 * KM_LAT), 4)
        on += 48.5 <= lat <= 50 and -85 <= lon <= -80
        rows.append({"dot": f"f{i:03d}", "x": x, "y": y, "lat": lat, "lon": lon})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    im = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(im)
    for r in rows:
        dr.ellipse((r["x"] - 7, r["y"] - 7, r["x"] + 7, r["y"] + 7), outline=(220, 0, 0), width=3)
    im.save(overlay)
    print(f"✅ {len(rows)} dots, {on} inside Ontario's lidar box (48.5–50°N, 85–80°W)")


if __name__ == "__main__":
    main(src=sys.argv[1], out=sys.argv[2], overlay=sys.argv[3])
