"""What sets ring-rich views apart: SIGÉOM bedrock class and distances to faults, lineaments, EM anomalies, mineral
occurrences and drill holes, each added alone to view_covariates.py's primary Poisson fit with its cluster bootstrap.
Steps: table, fit, cluster, then mag and magfit for the aeromagnetic contours. Rules and lines: probe.md's freezes of
2026-11-22 and 2026-11-23. Run from the probe folder as -m boreal_rings.cause_tests.ring_rich_view_geology."""

import csv
import math
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from shapely import from_wkb
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform
from sklearn.linear_model import PoissonRegressor

from boreal_rings.cause_tests import view_covariates as cv

Q = Path("data/sigeom-q")
TABLE = Path("data/rich.csv")
BEDROCK = (
    ("ultramafic", "peridotite|serpentinite|dunite|pyroxenite|komatiite"),
    ("volcanic", "basalt|andesite|rhyolite|dacite|volcan|amphibolite|gabbro"),
    ("sedimentary", "wacke|mudrock|sandstone|siltstone|iron formation|paragneiss|dolostone|limestone|claystone"),
    ("intrusive", "tonalite|granodiorite|granite|monzonite|diorite|trondhjemite|syenite"),
)
DISTANCES = {
    "log_fault_km": ("Geologie_du_socle", "SGM_FAILL_REGIO_QC_LO"),
    "log_lineament_km": ("Geologie_du_socle", "F3E14_LINEAMENT"),
    "log_em_km": ("Anomalies_electromagnetiques", "F2E01_ANOMALIE"),
    "log_gite_km": ("Indices_gites_mines_et_carrieres", "F4E02_CORPS_MINERALISE"),
    "log_drill_km": ("Sondages", "F5E02_FORAGE_DIAMANT"),
}
MAG = Path("data/rich-mag.csv")
MAG_STEP, MAG_TERMS = 10.0, ("log_mag_grad", "mag_level")  # nT: every contour level in the box is a multiple of 10
BOX = (-80.5, 48.7, -76.9, 50.6)  # lon, lat: the labelled views plus 30 km, so every nearest feature is inside


def _geom(blob: bytes) -> BaseGeometry:
    env = [0, 32, 48, 48, 64][(blob[3] >> 1) & 7]
    return from_wkb(bytes(blob[8 + env :]))


def _features(theme: str, layer: str, cols: str = "") -> list:
    db = sqlite3.connect(Q / theme / "sigeom.gpkg")
    sql = (
        f'SELECT t.geom{cols} FROM "{layer}" t JOIN "rtree_{layer}_geom" r ON t.primaryindex = r.id '
        "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? AND t.geom IS NOT NULL"
    )
    return list(db.execute(sql, (BOX[0], BOX[2], BOX[1], BOX[3])))


def _bedrock_class(text: str) -> str:
    t = (text or "").lower()
    return next((name for name, pat in BEDROCK if re.search(pat, t)), "other")


def table() -> None:
    """Add the bedrock class and log distances to every row of covariates.csv."""
    rows = list(csv.DictReader(cv.TABLE.open()))
    zones = [(_geom(g), _bedrock_class(d)) for g, d in _features("Geologie_du_socle", "SGM_ZONE_GEOLO_QC_SO",
                                                                  ', t."ZGQ_DESCR_ANGLA"')]  # fmt: skip
    feats = {k: [transform(cv._proj, _geom(g)) for (g,) in _features(*v)] for k, v in DISTANCES.items()}
    for k, f in feats.items():
        print(f"{k}: {len(f)} features in the box", flush=True)
    for r in rows:
        lon, lat = float(r["lon"]), float(r["lat"])
        r["bedrock"] = next((c for g, c in zones if g.contains(Point(lon, lat))), "unmapped")
        p = Point(cv._km(lon, lat=lat))
        for k, f in feats.items():
            r[k] = round(math.log1p(min(p.distance(g) for g in f)), 4)
    with TABLE.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"✅ {len(rows)} views → {TABLE}; bedrock {dict(Counter(r['bedrock'] for r in rows))}")


def _boot(x: np.ndarray, *, y: np.ndarray, idx: dict, groups: list) -> tuple[np.ndarray, np.ndarray]:
    beta = PoissonRegressor(alpha=0, max_iter=1000).fit(x, y).coef_
    rng, boot = np.random.default_rng(cv.SEED), []
    for _ in range(cv.DRAWS):
        take = [i for g in rng.choice(groups, len(groups)) for i in idx[g]]
        boot.append(PoissonRegressor(alpha=0, max_iter=1000).fit(x[take], y[take]).coef_)
    return beta, np.array(boot)


def _run(rows: list[dict], *, name: str, keys: tuple[str, ...] = ()) -> None:
    counts = Counter(r["deposit"] for r in rows)
    ref = counts.most_common(1)[0][0]
    deps = sorted(g for g, n in counts.items() if g != ref and n >= 10)
    rows = [r for r in rows if r["deposit"] == ref or r["deposit"] in deps]
    base, _ = cv._design(rows, deps=deps)
    y = np.array([float(r["rings"]) for r in rows])
    cell = [
        f"{int(cv._km(float(r['lon']), lat=float(r['lat']))[0] // cv.CLUSTER_KM)},"
        f"{int(cv._km(float(r['lon']), lat=float(r['lat']))[1] // cv.CLUSTER_KM)}"
        for r in rows
    ]
    groups = sorted(set(cell))
    idx = {g: [i for i, c in enumerate(cell) if c == g] for g in groups}
    beds = Counter(r["bedrock"] for r in rows)
    pooled = [r["bedrock"] if beds[r["bedrock"]] >= 10 else "other" for r in rows]
    bref = Counter(pooled).most_common(1)[0][0]
    terms: dict[str, np.ndarray] = {
        f"bedrock:{c}": np.array([[float(b == c)] for b in pooled]) for c in sorted(set(pooled)) if c != bref
    } if not keys else {}  # fmt: skip
    for k in keys or DISTANCES:
        v = np.array([float(r[k]) for r in rows])
        terms[k] = ((v - v.mean()) / v.std())[:, None]
    groups_of = {
        k: ([k] if not k.startswith("bedrock:") else [t for t in terms if t.startswith("bedrock:")]) for k in terms
    }
    seen, res = set(), {}
    for k, cols in groups_of.items():
        if k in seen:
            continue
        seen |= set(cols)
        x = np.column_stack([base, *[terms[c] for c in cols]])
        beta, b = _boot(x, y=y, idx=idx, groups=groups)
        for j, c in enumerate(cols):
            i = base.shape[1] + j
            p = min(1.0, 2 * min((b[:, i] <= 0).mean(), (b[:, i] >= 0).mean()))
            res[c] = (math.exp(beta[i]), *np.exp(np.percentile(b[:, i], [2.5, 97.5])), p)
    order = sorted(res, key=lambda c: res[c][3])
    holm = {
        c: min(1.0, max(res[d][3] * (len(res) - k) for k, d in enumerate(order[: order.index(c) + 1]))) for c in res
    }
    print(f"{name}: {len(rows)} views, {int(y.sum())} rings; bedrock reference {bref} {dict(Counter(pooled))}")
    for c in res:
        rr, lo, hi, p = res[c]
        sets = holm[c] < cv.ALPHA and not lo <= 1 <= hi
        print(f"  {c}: rate ratio {rr:.2f} [{lo:.2f}, {hi:.2f}], p {p:.3f}, Holm p {holm[c]:.3f}, sets apart {sets}")


def _km_median(rows: list[dict], *, k: str) -> float:
    return math.expm1(float(np.median([float(r[k]) for r in rows])))


def fit() -> None:
    """Primary fit and the fit without u000, then the descriptive read at u000 and over the rich views."""
    rows = list(csv.DictReader(TABLE.open()))
    _run(rows, name="primary")
    _run([r for r in rows if r["view"] != "u000"], name="without u000")
    u = next(r for r in rows if r["view"] == "u000")
    rich = [r for r in rows if int(r["rings"]) >= 4]
    empty = [r for r in rows if int(r["rings"]) == 0]
    print(f"read beside: u000 bedrock {u['bedrock']}; rich views' bedrock {dict(Counter(r['bedrock'] for r in rich))}")
    print(f"  empty views' bedrock {dict(Counter(r['bedrock'] for r in empty))}")
    for k in DISTANCES:
        vals = np.array([float(r[k]) for r in rows])
        pct = (vals < float(u[k])).mean()
        print(f"  {k}: u000 {math.expm1(float(u[k])):.1f} km (percentile {pct:.2f}); "
              f"median rich {_km_median(rich, k=k):.1f} km, empty {_km_median(empty, k=k):.1f} km")  # fmt: skip


def _moran(z: np.ndarray, *, w: np.ndarray) -> float:
    return float(len(z) * (z @ w @ z) / (w.sum() * (z @ z)))


def cluster() -> None:
    """Report Moran's I of the primary fit's Pearson residuals in four distance bands, then Gi* hotspots over 0-6 km."""
    rows = list(csv.DictReader(TABLE.open()))
    counts = Counter(r["deposit"] for r in rows)
    ref = counts.most_common(1)[0][0]
    deps = sorted(g for g, n in counts.items() if g != ref and n >= 10)
    rows = [r for r in rows if r["deposit"] == ref or r["deposit"] in deps]
    x, _ = cv._design(rows, deps=deps)
    y = np.array([float(r["rings"]) for r in rows])
    mu = PoissonRegressor(alpha=0, max_iter=1000).fit(x, y).predict(x)
    res = (y - mu) / np.sqrt(mu)
    xy = np.array([cv._km(float(r["lon"]), lat=float(r["lat"])) for r in rows])
    dist = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    z = res - res.mean()
    rng = np.random.default_rng(20261123)
    perms = [rng.permutation(len(z)) for _ in range(9999)]
    out = {}
    for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 25)):
        w = ((dist > lo) & (dist <= hi)).astype(float)
        np.fill_diagonal(w, 0)
        i = _moran(z, w=w)
        null = np.array([_moran(z[p], w=w) for p in perms])
        out[(lo, hi)] = (i, (1 + (null >= i).sum()) / (1 + len(null)), w.sum(1).mean())
    order = sorted(out, key=lambda b: out[b][1])
    holm = {
        b: min(1.0, max(out[c][1] * (len(out) - k) for k, c in enumerate(order[: order.index(b) + 1]))) for b in out
    }
    print(f"cluster: {len(rows)} views, {int(y.sum())} rings, residual SD {res.std():.2f}")
    for b, (i, p, nb) in out.items():
        print(f"  {b[0]}-{b[1]} km: I {i:.3f}, {nb:.1f} neighbours per view, p {p:.4f}, Holm p {holm[b]:.4f}, "
              f"clusters {i > 0 and holm[b] < cv.ALPHA}")  # fmt: skip
    w = (dist <= 6).astype(float)
    n, s = len(res), res.std()
    wi = w.sum(1)
    gi = (w @ res - res.mean() * wi) / (s * np.sqrt((n * (w**2).sum(1) - wi**2) / (n - 1)))
    hot = sorted(((g, r["view"], r["rings"]) for g, r in zip(gi, rows, strict=False) if g > 3.29), reverse=True)
    u = next(k for k, r in enumerate(rows) if r["view"] == "u000")
    print(
        f"  Gi* hotspots over 0-6 km (z > 3.29): {[(v, n, round(float(g), 1)) for g, v, n in hot]}; u000 z {gi[u]:.1f}"
    )


# Contour length in km inside a square around a view, and its length-weighted mean level in nT (nan if none).
def _contours(db: sqlite3.Connection, *, lon: float, lat: float, half_km: float) -> tuple[float, float]:
    cx, cy = cv._km(lon, lat=lat)
    sq = box(cx - half_km, cy - half_km, cx + half_km, cy + half_km)
    dlat, dlon = half_km / 111.2 * 1.2, half_km / (111.2 * math.cos(math.radians(lat))) * 1.2
    sql = (
        'SELECT t.geom, t."INTN" FROM "F2E03_COURBE_ISOVALEUR" t JOIN "rtree_F2E03_COURBE_ISOVALEUR_geom" r '
        "ON t.primaryindex = r.id "
        "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? AND t.geom IS NOT NULL"
    )
    total = weighted = 0.0
    for g, level in db.execute(sql, (lon - dlon, lon + dlon, lat - dlat, lat + dlat)):
        length = transform(cv._proj, _geom(g)).intersection(sq).length
        total, weighted = total + length, weighted + length * level
    return total, (weighted / total if total else math.nan)


def mag() -> None:
    """Add the mean field gradient (coarea) and the local field level to every row of rich.csv."""
    rows = list(csv.DictReader(TABLE.open()))
    db = sqlite3.connect(Q / "Geophysique" / "GEOPH_SIGEOM_QC.gpkg")
    for i, r in enumerate(rows):
        lon, lat = float(r["lon"]), float(r["lat"])
        length, level = _contours(db, lon=lon, lat=lat, half_km=1.25)
        _, around = _contours(db, lon=lon, lat=lat, half_km=5.0)
        r["mag_km"] = round(length, 3)
        r["log_mag_grad"] = round(math.log1p(MAG_STEP * length / 2.5**2), 4)
        r["mag_level"] = round(level - around, 1) if length and not math.isnan(around) else 0.0
        if i % 100 == 0:
            print(f"{i} of {len(rows)}", flush=True)
    with MAG.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"✅ {len(rows)} views → {MAG}; {sum(float(r['mag_km']) == 0 for r in rows)} with no contour")


def magfit(centre: str = "u000") -> None:
    """Magnetic terms in the primary fit and without u000, then the field around CENTRE against its surroundings."""
    rows = list(csv.DictReader(MAG.open()))
    if centre == "u000":
        _run(rows, name="primary", keys=MAG_TERMS)
        _run([r for r in rows if r["view"] != "u000"], name="without u000", keys=MAG_TERMS)
    u = next(r for r in rows if r["view"] == centre)
    ux, uy = cv._km(float(u["lon"]), lat=float(u["lat"]))
    far = {r["view"]: math.dist(cv._km(float(r["lon"]), lat=float(r["lat"])), (ux, uy)) for r in rows}
    near = [r for r in rows if far[r["view"]] <= 6]
    ring = [r for r in rows if 6 < far[r["view"]] <= 25]
    ps = {}
    for k in MAG_TERMS:
        a, b = [float(r[k]) for r in near], [float(r[k]) for r in ring]
        ps[k] = (np.median(a), np.median(b), mannwhitneyu(a, b, alternative="two-sided").pvalue)
    order = sorted(ps, key=lambda k: ps[k][2])
    holm = {k: min(1.0, max(ps[d][2] * (len(ps) - j) for j, d in enumerate(order[: order.index(k) + 1]))) for k in ps}
    print(f"field: {len(near)} views within 6 km of {centre} against {len(ring)} at 6-25 km")
    for k, (ma, mb, p) in ps.items():
        print(
            f"  {k}: median {ma:.2f} against {mb:.2f}, p {p:.4f}, Holm p {holm[k]:.4f}, distinct {holm[k] < cv.ALPHA}"
        )
    for k in MAG_TERMS:
        vals = np.array([float(r[k]) for r in rows])
        print(f"  {k} at {centre}: {float(u[k]):.2f} (percentile {(vals < float(u[k])).mean():.2f})")


if __name__ == "__main__":
    steps = {"table": table, "fit": fit, "cluster": cluster, "mag": mag, "magfit": magfit}
    steps[sys.argv[1]](*sys.argv[2:])
