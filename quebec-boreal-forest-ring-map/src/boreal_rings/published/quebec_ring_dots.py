"""Digitise Open File 3708 Figure 4 (page 35, 200 dpi render) into ring-dot priors with lon/lat.
North points left. Latitude follows the frame (x 311 = 50°N, x 1234 = 49°15′N). The printed 80°W bottom label
disagrees with Joutel and the provincial border, so longitude is fitted on the Matagami and Joutel town squares
(OSM points, looked up 2026-10-27); the fit puts the frame at about 79°44′W to 77°29′W.
"""

import csv
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage.feature import peak_local_max
from skimage.morphology import disk, opening

src, out = sys.argv[1], sys.argv[2]
TOWNS = {"Matagami": ((608.5, 270.5), (49.7576, -77.6300)), "Joutel": ((977.5, 811.5), (49.4623, -78.3085))}
g = np.asarray(Image.open(src).convert("L"))
a = g < 120
a[:, :318] = 0
a[:, 1228:] = 0
a[:165] = 0
a[1945:] = 0
a[150:625, 905:] = 0  # legend
for (x, y), _ in TOWNS.values():
    a[int(y) - 9 : int(y) + 10, int(x) - 9 : int(x) + 10] = 0
a[1313:1334, 534:555] = 0  # Les Mines Selbaie square
o = opening(a, disk(2))
d = nd.distance_transform_edt(o)
pk = peak_local_max(d, min_distance=3, threshold_abs=2.5, exclude_border=False)
lab, _ = nd.label(o)
boxes = nd.find_objects(lab)


# Dashes of the provincial border and bold labels survive the opening; a small dot's blob is about as tall as wide.
def _round(y: int, x: int) -> bool:
    sl = boxes[lab[y, x] - 1]
    h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
    return d[y, x] >= 5 or max(h, w) <= 2.6 * d[y, x] + 3


pk = [p for p in pk if _round(*p)]
(xm, ym), (_, lonm) = TOWNS["Matagami"]
(xj, yj), (_, lonj) = TOWNS["Joutel"]
b = (lonj - lonm) / (yj - ym)
rows = []
for i, (y, x) in enumerate(pk):
    lat = 50 - (x - 311) / (1234 - 311) * 0.75
    lon = lonm + (y - ym) * b
    rows.append(
        {
            "dot": f"d{i:03d}",
            "x": int(x),
            "y": int(y),
            "r_px": round(float(d[y, x]), 1),
            "lat": round(lat, 5),
            "lon": round(lon, 5),
        }
    )
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"✅ {len(rows)} dots; frame lon {lonm + (1954 - ym) * b:.3f} to {lonm + (157 - ym) * b:.3f}")
