"""Pool every published ring selection (GSC Open File 3708 Figs. 4 and 5, OGS OFR 6145's Fig. 21.3 database and its
drilled rings, Brauneder 2012) and contrast it with the 298 lidar rings on place, size and substrate. Writes the pooled
table, a log and a figure to results/published-sets.*. Exploratory, after the note's freeze.
Run from the probe folder: uv run python -m boreal_rings.published.published_ring_sets"""

import csv
import json
import math

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from probe_common import figstyle
from probe_common.figstyle import BLUE, FAINT, INK, INK2, ORANGE, SKY, label_at
from pyproj import Transformer
from scipy import ndimage as ndi
from skimage.draw import line, polygon
from skimage.feature import peak_local_max

from boreal_rings.cause_tests.ontario_gas_ring_domes import RINGS as DRILLED

OUT = "results/published-sets"
FIG213 = "data/ogs-ofr6145-fig21-3.png"  # pdfimages of OFR6145.pdf page 204, 300 ppi
# Fig. 21.3's map frame corners in image px and the graticule values printed at them.
CORNERS = (
    ((107, 60), (-87.0, 51.0)),
    ((1727, 129), (-79.5, 51.0)),
    ((1767, 957), (-79.5, 47.5)),
    ((56, 908), (-87.0, 47.5)),
)
SCALE_BOX = (slice(820, 960), slice(40, 260))  # rows, cols of the scale bar in the map's dark south-west
LEADERS = (((562, 159), (1751, 997)), ((300, 385), (602, 999)))  # the inset's two leader lines, x, y px
# Legend dot diameters in px (about 5, 16, 26, 36, 45) split at the midpoints into its diameter classes in m.
CLASSES = ((11, "0-199"), (21, "200-499"), (31, "500-799"), (40, "800-999"), (99, "1000-2000"))
# Fig. 21.4, read by eye (about ±15 m): ring diameter in m at each percentile, logged areas excluded.
PCT = (2, 5, 10, 25, 50, 75, 90, 95, 98)
PRECAMBRIAN = (40, 75, 85, 100, 132, 260, 520, 680, 879)
PHANEROZOIC = (65, 80, 105, 235, 390, 585, 850, 985, 1325)
# Fig. 21.5, read by eye (about ±5 points): % likelihood of ring surface area per unit against the study area.
FIG215 = {"till": 90, "glaciolacustrine": 120, "organic": 135, "glaciomarine and marine": 630}
LCC = Transformer.from_crs(4326, "+proj=lcc +lat_1=44.5 +lat_2=53.5 +lat_0=49 +lon_0=-83 +datum=NAD83", always_xy=True)
# OFR 6145's R1-R9, placed from its town distances, which run loose (Bean, its R0, is "60 km NW" of Hearst but 44 km).
TOWNS = {"Hearst": (49.6915, -83.6545), "Nakina": (50.1736, -86.7072), "Geraldton": (49.7237, -86.9541)}
OGS_R = (("R1", "Hearst", 25, 90), ("R2", "Hearst", 50, 180), ("R3", "Hearst", 20, 247.5), ("R4", "Hearst", 75, 0),
         ("R6", "Nakina", 125, 67.5), ("R7", "Nakina", 125, 67.5), ("R8", "Geraldton", 110, 45),
         ("R9", "Nakina", 80, 90))  # fmt: skip


# Proportional black dots with white outlines; dots over logged (white) ground print hollow and are missed.
def _fig213() -> list[dict]:
    a = np.array(Image.open(FIG213).convert("L"))
    inside = np.zeros(a.shape, bool)
    rr, cc = polygon([c[0][1] for c in CORNERS], [c[0][0] for c in CORNERS], a.shape)
    inside[rr, cc] = True
    inside = ndi.binary_erosion(inside, iterations=9)
    inside[SCALE_BOX] = False
    for (x0, y0), (x1, y1) in LEADERS:
        band = np.zeros(a.shape, bool)
        band[line(y0, x0, y1, x1)] = True
        inside &= ~ndi.binary_dilation(band, iterations=4)
    dt = ndi.distance_transform_edt((a <= 2) & inside)
    peaks = sorted(
        ((2 * dt[y, x], x, y) for y, x in peak_local_max(dt, min_distance=2, threshold_abs=2.4)), reverse=True
    )
    keep: list[tuple[float, int, int]] = []
    for d, x, y in peaks:  # a peak inside a bigger dot's core is that dot, not another ring
        if all((x - kx) ** 2 + (y - ky) ** 2 > (0.3 * kd + 1) ** 2 for kd, kx, ky in keep):
            keep.append((d, x, y))
    px = np.array([[c[0][0], c[0][1], 1.0] for c in CORNERS])
    xy = np.array([LCC.transform(*c[1]) for c in CORNERS])
    fit, res, *_ = np.linalg.lstsq(px, xy, rcond=None)
    print(f"Fig. 21.3 frame fit: corner rms {math.sqrt(res.sum() / 4) / 1000:.1f} km")
    out = []
    for i, (d, x, y) in enumerate(keep):
        lon, lat = LCC.transform(*(np.array([x, y, 1.0]) @ fit), direction="INVERSE")
        out.append({"source": "OGS OFR 6145 Fig. 21.3", "id": f"o{i:04d}", "lat": round(lat, 5), "lon": round(lon, 5),
                    "d_m": "", "d_class": next(c for lim, c in CLASSES if d < lim), "pm_km": 3})  # fmt: skip
    return out


def _offset(lat: float, lon: float, km: float, bearing: float) -> tuple[float, float]:
    b = math.radians(bearing)
    return lat + km * math.cos(b) / 111.2, lon + km * math.sin(b) / (111.2 * math.cos(math.radians(lat)))


def _pooled() -> list[dict]:
    rows = _fig213()
    with open("data/priors.csv") as f:
        rows += [{"source": "GSC OF 3708 Fig. 4", "id": r["dot"], "lat": float(r["lat"]), "lon": float(r["lon"]),
                  "d_m": "", "d_class": "", "pm_km": 2} for r in csv.DictReader(f)]  # fmt: skip
    with open("01-priors/fig5-dots.csv") as f:
        rows += [{"source": "GSC OF 3708 Fig. 5", "id": r["dot"], "lat": float(r["lat"]), "lon": float(r["lon"]),
                  "d_m": "", "d_class": "", "pm_km": 15} for r in csv.DictReader(f)]  # fmt: skip
    rows += [{"source": "Brauneder 2012", "id": r["name"], "lat": r["lat"], "lon": r["lon"], "d_m": r["d"], "d_class": "",
              "pm_km": 0.1} for r in DRILLED]  # fmt: skip
    for rid, town, km, bearing in OGS_R:
        lat, lon = _offset(*TOWNS[town], km, bearing)
        rows.append({"source": "OGS OFR 6145 R1-R9", "id": rid, "lat": round(lat, 4), "lon": round(lon, 4), "d_m": "",
                     "d_class": "", "pm_km": 20})  # fmt: skip
    return rows


# Nearest distance in km from each point of a (lat, lon rows) to any of b.
def _km(a: np.ndarray, *, b: np.ndarray) -> np.ndarray:
    ax, ay = LCC.transform(a[:, 1], a[:, 0])
    bx, by = LCC.transform(b[:, 1], b[:, 0])
    return np.sqrt((ax[:, None] - bx[None]) ** 2 + (ay[:, None] - by[None]) ** 2).min(1) / 1000


def main() -> None:
    """Pool the published ring sets, write them and compare them with the lidar rings."""
    rows = _pooled()
    with open(f"{OUT}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    his = json.load(open("data/rings-298.json"))
    H = np.array([[r["lat"], r["lon"]] for r in his])
    d = np.array([r["d"] for r in his])
    sets = {
        s: np.array([[r["lat"], r["lon"]] for r in rows if r["source"] == s])
        for s in dict.fromkeys(r["source"] for r in rows)
    }
    ogs = [r for r in rows if r["source"].endswith("21.3")]
    ogs_xy = sets["OGS OFR 6145 Fig. 21.3"]
    for s, p in sets.items():
        print(
            f"{s}: {len(p)} rings, lon {p[:, 1].min():.1f} to {p[:, 1].max():.1f}, lat {p[:, 0].min():.1f} to {p[:, 0].max():.1f}"
        )
    print(
        f"his lidar rings: {len(H)}, lon {H[:, 1].min():.1f} to {H[:, 1].max():.1f}; in Ontario (west of 79.52 W) {(H[:, 1] < -79.52).sum()}"
    )
    print("\nplace check, nearest Fig. 21.3 dot to each drilled ring and to his Ontario rings:")
    for r, k in zip(DRILLED, _km(np.array([[r["lat"], r["lon"]] for r in DRILLED]), b=ogs_xy), strict=False):
        print(f"  {r['name']} ({r['d']} m): {k:.1f} km")
    west = H[:, 1] < -79.52
    kw = _km(H[west], b=ogs_xy)
    for (lat, lon), dd, k in zip(H[west], d[west], kw, strict=False):
        print(f"  his ring {lat:.4f}, {lon:.4f} ({dd} m): {k:.1f} km")
    rng = np.random.default_rng(seed=0)
    chance = _km(np.column_stack([rng.uniform(47.6, 51.0, 5000), rng.uniform(-86.9, -79.6, 5000)]), b=ogs_xy)
    print(f"  chance: random points in the frame within 5 km of a dot {(chance <= 5).mean():.2f}, his Ontario rings "
          f"{(kw <= 5).mean():.2f} ({(kw <= 5).sum()} of {len(kw)}); drilled rings within 5 km 2 of 4")  # fmt: skip
    f5 = sets["GSC OF 3708 Fig. 5"]
    f5o = f5[(f5[:, 1] < -79.5) & (f5[:, 1] > -87) & (f5[:, 0] > 47.5) & (f5[:, 0] < 51)]
    k5 = _km(f5o, b=ogs_xy)
    print(f"GSC Fig. 5 dots inside the Fig. 21.3 frame: {len(f5o)}; nearest OGS dot median {np.median(k5):.1f} km, "
          f"within 15 km {(k5 <= 15).sum()}; random points within 15 km {(chance <= 15).mean():.2f}")  # fmt: skip
    print("\noverlap with his rings (his views were drawn around Fig. 4's dots, so Fig. 4 overlap is by design):")
    for s in ("GSC OF 3708 Fig. 4", "GSC OF 3708 Fig. 5"):
        k, back = _km(H, b=sets[s]), _km(sets[s], b=H)
        print(f"  {s}: his rings within 5 km of a dot {(k <= 5).sum()} of {len(H)}, median {np.median(k):.1f} km; "
              f"dots with a ring of his within 5 km {(back <= 5).sum()} of {len(back)}")  # fmt: skip
    print("\nsize: his lidar diameters against Fig. 21.4 (m) at each percentile")
    mine = np.percentile(d, PCT)
    for p, m, pc, ph in zip(PCT, mine, PRECAMBRIAN, PHANEROZOIC, strict=False):
        print(f"  {p:>2}th: his {m:.0f}, OGS Precambrian {pc}, Phanerozoic {ph}")
    print("  Fig. 21.3 classes, shares of detected dots, against his (all and in the classes OGS can show):")
    for _, c in CLASSES:
        lo, hi = map(int, c.split("-"))
        print(f"  {c} m: OGS {sum(r['d_class'] == c for r in ogs) / len(ogs):.2f} (n {sum(r['d_class'] == c for r in ogs)}), "
              f"his {((d >= lo) & (d <= hi)).mean():.2f}")  # fmt: skip
    east = [r for r in ogs if r["lon"] > -82]
    print(
        f"  east of 82 W (the till cluster the report names): OGS 0-199 m share {sum(r['d_class'] == '0-199' for r in east) / len(east):.2f} of {len(east)}"
    )
    print(
        "\nsubstrate: Fig. 21.5 ring likelihood relative to organic, against his rate ratios (covariates.log, organic = 1)"
    )
    for unit, v in FIG215.items():
        print(f"  {unit}: OGS {v / FIG215['organic']:.2f}")
    _figure(sets, H=H, d=d)


def _figure(sets: dict, *, H: np.ndarray, d: np.ndarray) -> None:
    figstyle.apply()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.7, 1]})
    ax.scatter(sets["OGS OFR 6145 Fig. 21.3"][:, 1], sets["OGS OFR 6145 Fig. 21.3"][:, 0], s=1.5, color=FAINT)
    ax.scatter(sets["GSC OF 3708 Fig. 5"][:, 1], sets["GSC OF 3708 Fig. 5"][:, 0], s=4, color=SKY)
    ax.scatter(sets["GSC OF 3708 Fig. 4"][:, 1], sets["GSC OF 3708 Fig. 4"][:, 0], s=3, color=BLUE)
    ax.scatter(H[:, 1], H[:, 0], s=3, color=ORANGE)
    ax.scatter(sets["Brauneder 2012"][:, 1], sets["Brauneder 2012"][:, 0], s=14, marker="^", color=INK)
    ax.set(xlim=(-88, -72), ylim=(47.3, 52.5), xlabel="Longitude (°)", ylabel="Latitude (°)", aspect=1.5)
    label_at(ax, -86.6, 51.3, "OGS satellite rings", INK2)
    label_at(ax, -83.0, 52.2, "GSC Fig. 5", SKY)
    label_at(ax, -77.0, 51.0, "GSC Fig. 4", BLUE)
    label_at(ax, -78.0, 49.0, "lidar rings", ORANGE)
    label_at(ax, -83.85, 50.25, "drilled", INK)
    ax.set_title("a  Where each set lies")
    bx.plot(PCT, PRECAMBRIAN, color=INK2, marker="o", ms=3)
    bx.plot(PCT, PHANEROZOIC, color=INK2, marker="o", ms=3, ls="--")
    bx.plot(PCT, np.percentile(d, PCT), color=ORANGE, marker="o", ms=3)
    label_at(bx, 98, PRECAMBRIAN[-1], "OGS shield", INK2)
    label_at(bx, 98, PHANEROZOIC[-1], "OGS lowland", INK2)
    label_at(bx, 98, float(np.percentile(d, 98)), "lidar", ORANGE)
    bx.set(xlabel="Percentile", ylabel="Ring diameter (m)", xlim=(0, 118), ylim=(0, 1400))
    bx.set_title("b  Ring sizes")
    fig.savefig(f"{OUT}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
