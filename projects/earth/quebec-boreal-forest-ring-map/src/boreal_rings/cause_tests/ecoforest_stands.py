"""What Quebec's updated ecoforest map (carte écoforestière à jour, sheets 32E, 32F, 32K, 32L) records at the 298 rings
against their control circles: seven stand attributes at the circle centre, and whether stand boundaries follow the
circle. Rule and line: probe.md's freeze of 2026-11-24.
Run from the probe folder: uv run python -m boreal_rings.cause_tests.ecoforest_stands"""

import csv
import math

import numpy as np
import pyogrio
import shapely
from pyproj import Transformer
from scipy.stats import fisher_exact, mannwhitneyu

from boreal_rings.ring_set.ring_control_circles import controls, rings

SHEETS = ["32E", "32F", "32K", "32L"]
BBOX = (-79.6, 49.35, -77.4, 50.15)  # lon/lat box around every ring and control
EDGE_M, N_PTS = 15.0, 72
ALPHA, P_BAR, AUC_BAR = 0.05, 0.01, 0.60
OUT = "data/ecoforest.csv"
TO = Transformer.from_crs(4326, 32198, always_xy=True)
FIELDS = ["DEP_SUR", "CL_DRAI", "GR_ESS", "TYPE_COUV", "ORIGINE", "AN_ORIGINE", "CO_TER", "CL_AGE", "TYPE_ECO"]

TESTS = {  # attribute name: predicate on the stand at the centre
    "organic deposit (7)": lambda a: (a["DEP_SUR"] or "").startswith("7"),
    "lacustrine deposit (4)": lambda a: (a["DEP_SUR"] or "").startswith("4"),
    "till (1)": lambda a: (a["DEP_SUR"] or "").startswith("1"),
    "poor drainage (5x, 6x)": lambda a: (a["CL_DRAI"] or "")[:1] in ("5", "6"),
    "black spruce group (EN…)": lambda a: (a["GR_ESS"] or "").startswith("EN"),
    "burn origin (BR)": lambda a: a["ORIGINE"] == "BR",
    "non-forest land (CO_TER)": lambda a: bool(a["CO_TER"]),
}


# Stand polygons in EPSG:32198 and their attributes, from every sheet, inside BBOX.
def _stands() -> tuple[np.ndarray, list[dict]]:
    xs, ys = TO.transform([BBOX[0], BBOX[2], BBOX[0], BBOX[2]], [BBOX[1], BBOX[1], BBOX[3], BBOX[3]])
    box = (min(xs), min(ys), max(xs), max(ys))
    geoms, attrs = [], []
    for s in SHEETS:
        path = f"data/ecoforest/CARTE_ECO_MAJ_{s}.gdb"
        meta, _, geom, cols = pyogrio.raw.read(path, layer=f"PEE_MAJ_{s}", columns=FIELDS, bbox=box)
        if not meta["crs"].endswith("32198"):
            raise ValueError(meta["crs"])
        names = list(meta["fields"])
        geoms.append(shapely.from_wkb(geom))
        attrs += [
            {n: (None if v is None else str(v)) for n, v in zip(names, row, strict=True)}
            for row in zip(*cols, strict=True)
        ]
    return np.concatenate(geoms), attrs


def _holm(ps: list[float]) -> list[float]:
    order, m, out, run = np.argsort(ps), len(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        out[i] = run
    return out


def main() -> None:
    """Join every circle to its centre stand, score boundary-following, write data/ecoforest.csv, print both tests."""
    rs = rings()
    circles = [dict(r, kind="ring", ring=i) for i, r in enumerate(rs)] + [dict(c, kind="control") for c in controls(rs)]
    polys, attrs = _stands()
    tree, edges = shapely.STRtree(polys), shapely.STRtree(shapely.boundary(polys))
    rows = []
    for c in circles:
        x, y = TO.transform(c["lon"], c["lat"])
        hit = tree.query(shapely.Point(x, y), predicate="within")
        if len(hit) == 0:
            continue  # outside the map (Ontario, or a gap)
        a = attrs[int(hit[0])]
        t = np.linspace(0, 2 * math.pi, N_PTS, endpoint=False)
        pts = shapely.points(x + c["d"] / 2 * np.sin(t), y + c["d"] / 2 * np.cos(t))
        near = edges.query(pts, predicate="dwithin", distance=EDGE_M)  # (point index, edge index) pairs
        frac = len(set(near[0].tolist())) / N_PTS
        rows.append(dict(c, follow=frac, **{k: a[k] for k in FIELDS}))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, ["kind", "ring", "lat", "lon", "d", "view", "follow", *FIELDS], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ring = [r for r in rows if r["kind"] == "ring"]
    ctrl = [r for r in rows if r["kind"] == "control"]
    print(f"rings on the map {len(ring)} of {len(rs)}, controls {len(ctrl)}")
    ps, lines = [], []
    for name, f in TESTS.items():
        a, b = sum(map(f, ring)), sum(map(f, ctrl))
        odds, p = fisher_exact([[a, len(ring) - a], [b, len(ctrl) - b]])
        ps.append(p)
        lines.append(
            f"{name}: rings {a / len(ring):.2f}, controls {b / len(ctrl):.2f}, odds ratio {odds:.2f}, P {p:.2g}"
        )
    for line, ph in zip(lines, _holm(ps), strict=True):
        print(f"{line}, Holm {ph:.2g}{'  LINKED' if ph < ALPHA else ''}")
    fr, fc = [r["follow"] for r in ring], [r["follow"] for r in ctrl]
    u, p = mannwhitneyu(fr, fc, alternative="greater")
    auc = u / (len(fr) * len(fc))
    print(f"boundary follows the circle: median share rings {np.median(fr):.2f}, controls {np.median(fc):.2f}; "
          f"AUC {auc:.3f}, P {p:.2g}: {'PASS' if p < P_BAR and auc >= AUC_BAR else 'FAIL'}")  # fmt: skip


if __name__ == "__main__":
    main()
