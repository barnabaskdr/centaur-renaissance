"""Rings per labelled view against tree cover, bare-earth roughness, distance to SIGÉOM's mapped eskers and drumlins,
the Harricana moraine and the surficial deposit at the view centre: a Poisson fit with view-type terms and a
spatial-cluster bootstrap. Steps: fetch, table, fit. Rule and line: probe.md, freeze of 2026-11-21."""

import csv
import json
import math
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from shapely import from_wkb
from shapely.geometry import Point, shape
from shapely.ops import transform
from sklearn.linear_model import PoissonRegressor

from boreal_rings.cause_tests import bare_earth_rim_signal as terrain

LAT0, CLUSTER_KM, DRAWS, SEED, ALPHA = 49.65, 10.0, 2000, 20261121, 0.05
Q = Path("data/sigeom-q")
TABLE = Path("data/covariates.csv")
VIEW_FILES = (
    "data/new-views.json",
    "data/new-views-r3.json",
    "data/new-views-r3b.json",
    "data/new-views-field.json",
    "data/new-views-r4.json",
)
# view type absorbs how each round chose its views: literature dots, random off-dot, dense beside known rings,
# stratified by deposit
TYPES = {"d": "dot", "n": "random", "t": "random", "u": "dense", "f": "dense", "s": "strata"}
# SIGÉOM deposit code prefix -> group, read off the study area's legend (SGM_ZONE_MORPH_QC_SO) before the freeze
DEPOSITS = {"O": "organic", "T": "till", "LG": "glaciolacustrine", "L": "glaciolacustrine", "A": "alluvial"}
TERMS = ["cover", "rough", "log_esker_km", "log_drumlin_km", "harricana"]


def _km(lon: float, *, lat: float) -> tuple[float, float]:
    return (lon + 78.5) * 111.2 * math.cos(math.radians(LAT0)), (lat - LAT0) * 111.2


def _proj(x: float, y: float, z: float | None = None) -> tuple[float, float]:
    return _km(x, lat=y)


def _views() -> dict[str, dict]:
    pos = {r["dot"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open("data/priors.csv"))}
    for f in VIEW_FILES:
        pos |= {v["view"]: (v["lat"], v["lon"]) for v in json.load(open(f))}
    rows = list(csv.DictReader(open("data/ring-confirm-all.csv")))
    out = {}
    for d in {r["dot"] for r in rows}:
        verdicts = [r["verdict"] for r in rows if r["dot"] == d]
        if any(v in ("ring", "none") for v in verdicts):
            out[d] = {"lat": pos[d][0], "lon": pos[d][1], "rings": verdicts.count("ring")}
    return out


def fetch() -> None:
    """Fetch the hillshade of every labelled view that lacks one."""
    views = _views()
    for d, v in sorted(views.items()):
        terrain._get(d, v=v)
    print(f"✅ hillshade for {len(views)} labelled views")


def _cover(d: str) -> float:
    a = np.asarray(Image.open(f"data/lidar/{d}.png").convert("RGBA")).astype(int)
    ok, rgb = a[..., 3] > 10, a[..., :3]
    treed = ok & ((rgb.max(-1) - rgb.min(-1) > 40) | (rgb.mean(-1) < 150))
    return float(treed.sum() / max(ok.sum(), 1))


def _rough(d: str) -> float:
    g = Image.open(terrain.OUT / f"{d}.png").convert("L")
    a, b = np.asarray(g).astype(float), np.asarray(g.filter(ImageFilter.GaussianBlur(20))).astype(float)
    return float(np.abs(a - b)[a > 0].mean())


def _lines(name: str) -> list:
    return [transform(_proj, shape(f["geometry"])) for f in json.load(open(Q / f"{name}.json"))["features"]]


def _deposit(lon: float, *, lat: float, db: sqlite3.Connection, layer: str, field: str) -> str:
    p = Point(lon, lat)
    rtree = f"rtree_{layer}_geom"
    for geom, code in db.execute(
        f'SELECT t.geom, t."{field}" FROM "{layer}" t JOIN "{rtree}" r ON t.primaryindex = r.id '
        "WHERE r.minx <= ? AND r.maxx >= ? AND r.miny <= ? AND r.maxy >= ?",
        (lon, lon, lat, lat),
    ):
        flags = geom[3]
        env = [0, 32, 48, 48, 64][(flags >> 1) & 7]
        if from_wkb(bytes(geom[8 + env :])).contains(p):
            return next((g for k, g in DEPOSITS.items() if str(code).startswith(k)), "other")
    return "unmapped"


def table() -> None:
    """Write one row per labelled view with its ring count and covariates."""
    views = _views()
    eskers, drumlins = _lines("Quat_Eskers_generaux"), _lines("Quat_Formes_fuselees_generales")
    harr = [
        transform(_proj, shape(f["geometry"]))
        for f in json.load(open(Q / "Quat_Entites_quaternaires_majeures.json"))["features"]
        if f["properties"].get("EGM_TOPONYME") == "Harricana"
    ]
    db = sqlite3.connect(next(Q.glob("*.gpkg")))
    layer, field = sys.argv[2], sys.argv[3]
    with TABLE.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["view", "type", "lat", "lon", "rings", *TERMS, "deposit"])
        for d, v in sorted(views.items()):
            p = Point(_km(v["lon"], lat=v["lat"]))
            row = [
                _cover(d),
                _rough(d),
                math.log1p(min(p.distance(e) for e in eskers)),
                math.log1p(min(p.distance(e) for e in drumlins)),
                int(any(h.contains(p) for h in harr)),
            ]
            dep = _deposit(v["lon"], lat=v["lat"], db=db, layer=layer, field=field)
            w.writerow([d, TYPES[d[0]], v["lat"], v["lon"], v["rings"], *(round(x, 4) for x in row), dep])
    print(f"✅ {len(views)} views → {TABLE}; deposits {Counter(r['deposit'] for r in csv.DictReader(TABLE.open()))}")


def _design(rows: list[dict], *, deps: list[str]) -> tuple[np.ndarray, list[str]]:
    terms = [t for t in TERMS if len({r[t] for r in rows}) > 1]  # a term constant after the deposit filter is dropped
    x = np.array([[float(r[t]) for t in terms] for r in rows])
    x = (x - x.mean(0)) / x.std(0)
    cols = list(terms)
    for g in deps:
        x = np.column_stack([x, [float(r["deposit"] == g) for r in rows]])
        cols.append(f"deposit:{g}")
    for t in ("random", "dense", "strata"):
        if any(r["type"] == t for r in rows):
            x = np.column_stack([x, [float(r["type"] == t) for r in rows]])
            cols.append(f"type:{t}")
    return x, cols


def _fit(rows: list[dict], name: str) -> None:
    counts = Counter(r["deposit"] for r in rows)
    ref = counts.most_common(1)[0][0]
    deps = sorted(g for g, n in counts.items() if g != ref and n >= 10)
    rows = [r for r in rows if r["deposit"] == ref or r["deposit"] in deps]
    x, cols = _design(rows, deps=deps)
    y = np.array([float(r["rings"]) for r in rows])
    cell = [f"{int(_km(float(r['lon']), lat=float(r['lat']))[0] // CLUSTER_KM)}," for r in rows]
    cell = [
        c + str(int(_km(float(r["lon"]), lat=float(r["lat"]))[1] // CLUSTER_KM))
        for c, r in zip(cell, rows, strict=False)
    ]
    groups = sorted(set(cell))
    idx = {g: [i for i, c in enumerate(cell) if c == g] for g in groups}
    beta = PoissonRegressor(alpha=0, max_iter=1000).fit(x, y).coef_
    rng, boot = np.random.default_rng(SEED), []
    for _ in range(DRAWS):
        take = [i for g in rng.choice(groups, len(groups)) for i in idx[g]]
        boot.append(PoissonRegressor(alpha=0, max_iter=1000).fit(x[take], y[take]).coef_)
    b = np.array(boot)
    p = np.minimum(1, 2 * np.minimum((b <= 0).mean(0), (b >= 0).mean(0)))
    tested = [i for i, c in enumerate(cols) if not c.startswith("type:")]
    order = sorted(tested, key=lambda i: p[i])
    holm = {
        i: min(1.0, max(p[j] * (len(tested) - k) for k, j in enumerate(order[: order.index(i) + 1]))) for i in tested
    }
    print(
        f"{name}: {len(rows)} views, {int(y.sum())} rings, {len(groups)} clusters of {CLUSTER_KM:.0f} km; deposit reference {ref}"
    )
    for i, c in enumerate(cols):
        lo, hi = np.percentile(b[:, i], [2.5, 97.5])
        tail = f", Holm p {holm[i]:.3f}, associated {holm[i] < ALPHA}" if i in holm else ""
        print(f"  {c}: rate ratio {math.exp(beta[i]):.2f} [{math.exp(lo):.2f}, {math.exp(hi):.2f}], p {p[i]:.3f}{tail}")


def fit() -> None:
    """Primary fit over every labelled view, then the sensitivities: without u000, and dot and random views only."""
    rows = list(csv.DictReader(TABLE.open()))
    _fit(rows, "primary")
    _fit([r for r in rows if r["view"] != "u000"], "without u000")
    _fit([r for r in rows if r["type"] != "dense"], "dot and random views")


if __name__ == "__main__":
    {"fetch": fetch, "table": table, "fit": fit}[sys.argv[1]]()
