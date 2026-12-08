"""Frozen mine test: do Europe's STEADY flag clusters lie within RADIUS_M of mapped extraction more often than
same-country random listed points? Units, controls and verdict are frozen in probe.md (2026-12-08) before any
extraction layer is read. Writes out/mine_proximity.txt and out/mine_proximity_units.csv. Run from the probe folder."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
from scipy.stats import fisher_exact

from heritage_subsidence.hungary_cells import laea

RADIUS_M, LINK_M, CLEAR_M, NEAR_M = 2_000, 3_000, 3_000, 30_000
SENSITIVITY_RADII_M = (1_000, 5_000)
DRAW, SEED, ALPHA = 10, 2026, 0.05
EUROPE = (-32.0, 27.0, 45.0, 72.0)  # lon/lat box holding every EGMS country, for the Maus polygons
REG_COLS = {"qid", "country", "lat", "lon", "rel", "flagged"}
DL = Path("dl/extraction")
OUT = Path("out")


def _xy(lat: np.ndarray, *, lon: np.ndarray) -> np.ndarray:
    x, y = laea(lat, lon=lon)
    return np.column_stack([x, y])


def _clusters(flags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cc, g in flags.groupby("country", sort=True):
        xy = _xy(g["lat"].to_numpy(), lon=g["lon"].to_numpy())
        pairs = KDTree(xy).query_pairs(r=LINK_M, output_type="ndarray")
        adj = np.zeros((len(g), len(g)), dtype=bool)
        adj[pairs[:, 0], pairs[:, 1]] = True
        _, label = connected_components(adj, directed=False)
        for k in np.unique(label):
            m = label == k
            rows.append({"country": cc, "x": xy[m, 0].mean(), "y": xy[m, 1].mean(), "members": int(m.sum())})
    return pd.DataFrame(rows)


def _controls(*, clusters: pd.DataFrame, register: pd.DataFrame, flagged: pd.DataFrame, near: bool) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for cc, cl in clusters.groupby("country", sort=True):
        pool = register[register["country"] == cc]
        pxy = _xy(pool["lat"].to_numpy(), lon=pool["lon"].to_numpy())
        fl = flagged[flagged["country"] == cc]
        d, _ = KDTree(_xy(fl["lat"].to_numpy(), lon=fl["lon"].to_numpy())).query(pxy)
        pxy = pxy[d >= CLEAR_M]
        for _, c in cl.iterrows():
            cand = pxy
            if near:
                dist = np.hypot(pxy[:, 0] - c["x"], pxy[:, 1] - c["y"])
                cand = pxy[dist <= NEAR_M]
            pick = rng.choice(len(cand), size=min(DRAW, len(cand)), replace=False)
            rows += [{"country": cc, "x": x, "y": y} for x, y in cand[pick]]
    return pd.DataFrame(rows)


def _osm() -> np.ndarray:
    parts = [pd.read_csv(p) for p in sorted((DL / "osm").glob("*.csv"))]
    pts = pd.concat(parts).dropna(subset=["@lat", "@lon"]).drop_duplicates(subset=["@type", "@id"])
    return _xy(pts["@lat"].to_numpy(dtype=float), lon=pts["@lon"].to_numpy(dtype=float))


# GeoPackage geometry: 'GP', version, flags (envelope code in bits 1-3), srs id, envelope, then WKB.
def _gpkg_wkb(blob: bytes) -> bytes:
    envelope = (0, 32, 48, 48, 64)[(blob[3] >> 1) & 0b111]
    return blob[8 + envelope :]


def _maus() -> np.ndarray:
    con = sqlite3.connect(DL / "global_mining_polygons_v2.gpkg")
    table, column = con.execute("SELECT table_name, column_name FROM gpkg_geometry_columns").fetchone()
    blobs = [b for (b,) in con.execute(f'SELECT "{column}" FROM "{table}"')]
    con.close()
    geoms = shapely.from_wkb([_gpkg_wkb(b) for b in blobs])
    lon0, lat0, lon1, lat1 = EUROPE
    geoms = geoms[shapely.intersects(geoms, shapely.box(lon0, lat0, lon1, lat1))]

    def to_xy(coords: np.ndarray) -> np.ndarray:
        return _xy(coords[:, 1], lon=coords[:, 0])

    return shapely.transform(geoms, to_xy)


def _near(xy: np.ndarray, *, layer: np.ndarray, radius: float) -> np.ndarray:
    tree = shapely.STRtree(layer)
    idx, _ = tree.query(shapely.points(xy), predicate="dwithin", distance=radius)
    hit = np.zeros(len(xy), dtype=bool)
    hit[idx] = True
    return hit


def _line(name: str, *, f: np.ndarray, c: np.ndarray) -> tuple[str, float]:
    a, b, k, n = int(f.sum()), len(f), int(c.sum()), len(c)
    odds, p = fisher_exact([[a, b - a], [k, n - k]], alternative="greater")
    return f"{name}: clusters {a}/{b} ({a / b:.0%}), controls {k}/{n} ({k / n:.0%}), odds {odds:.2f}, p {p:.4g}", p


def main() -> None:
    """Print the frozen verdict and its reported sensitivities."""
    vet = pd.read_csv(OUT / "europe_flag_vetting.csv")
    clusters = _clusters(vet[vet["verdict"] == "STEADY"])
    reg = pd.read_csv(OUT / "europe_monuments_relative.csv", usecols=lambda k: k in REG_COLS)
    flagged = reg[reg["flagged"]]
    register = reg[reg["rel"].notna() & ~reg["flagged"]]
    ctrl = _controls(clusters=clusters, register=register, flagged=flagged, near=False)
    ctrl_near = _controls(clusters=clusters, register=register, flagged=flagged, near=True)
    osm, maus = _osm(), _maus()
    both = np.concatenate([shapely.points(osm), maus])
    cxy, kxy, nxy = clusters[["x", "y"]].to_numpy(), ctrl[["x", "y"]].to_numpy(), ctrl_near[["x", "y"]].to_numpy()
    lines = [f"STEADY flags {int((vet['verdict'] == 'STEADY').sum())} in {len(clusters)} clusters (link {LINK_M} m)"]
    lines.append(f"layers: OSM {len(osm)} points, Maus {len(maus)} polygons; controls seed {SEED}")
    f_hit = _near(cxy, layer=both, radius=RADIUS_M)
    k_hit = _near(kxy, layer=both, radius=RADIUS_M)
    text, p = _line(f"VERDICT, both layers, {RADIUS_M} m, same-country controls", f=f_hit, c=k_hit)
    lines += [text, "MINE-LINKED" if p < ALPHA else "NOT LINKED", "sensitivities (reported, not the verdict):"]
    lines.append(_line(f"  3-{NEAR_M // 1000} km controls", f=f_hit, c=_near(nxy, layer=both, radius=RADIUS_M))[0])
    for name, layer in (("OSM only", shapely.points(osm)), ("Maus only", maus)):
        f_l, k_l = _near(cxy, layer=layer, radius=RADIUS_M), _near(kxy, layer=layer, radius=RADIUS_M)
        lines.append(_line(f"  {name}", f=f_l, c=k_l)[0])
    for r in SENSITIVITY_RADII_M:
        lines.append(_line(f"  {r} m", f=_near(cxy, layer=both, radius=r), c=_near(kxy, layer=both, radius=r))[0])
    clusters["near_extraction"] = f_hit
    clusters.to_csv(OUT / "mine_proximity_units.csv", index=False)
    (OUT / "mine_proximity.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
