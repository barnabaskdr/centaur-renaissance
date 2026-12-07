"""Frozen first milestone: join Hungary's nationally protected monuments (muemlekem.hu points) to the EGMS 2020-2025
Ortho 100 m cells, test the kill criterion and rank monuments by vertical velocity.
Run from the probe folder; no arguments."""

import csv
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DL = Path("dl")
REG = Path("dl/muemlekem")
CELL_M = 100  # Ortho grid spacing; a monument carries the cell whose centre lies within half a spacing on each axis
SIGMA = 2.0  # a velocity stands clear of the product's uncertainty when |v| exceeds this many mean_velocity_std
COLS = ["easting", "northing", "mean_velocity", "mean_velocity_std"]


def laea(lat: np.ndarray, *, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:3035 forward: Snyder 1987 ellipsoidal LAEA on GRS80, origin 52N 10E, false origin 4321000 / 3210000."""
    a, f = 6378137.0, 1 / 298.257222101
    e = np.sqrt(2 * f - f * f)

    def q(phi):
        s = np.sin(phi)
        return (1 - e * e) * (s / (1 - e * e * s * s) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))

    phi, lam, phi0, lam0 = np.radians(lat), np.radians(lon), np.radians(52.0), np.radians(10.0)
    qp, q0, qv = q(np.pi / 2), q(phi0), q(phi)
    rq = a * np.sqrt(qp / 2)
    b0, bv = np.arcsin(q0 / qp), np.arcsin(qv / qp)
    m0 = np.cos(phi0) / np.sqrt(1 - e * e * np.sin(phi0) ** 2)
    d = a * m0 / (rq * np.cos(b0))
    big = rq * np.sqrt(2 / (1 + np.sin(b0) * np.sin(bv) + np.cos(b0) * np.cos(bv) * np.cos(lam - lam0)))
    x = 4321000.0 + big * d * np.cos(bv) * np.sin(lam - lam0)
    y = 3210000.0 + (big / d) * (np.cos(b0) * np.sin(bv) - np.sin(b0) * np.cos(bv) * np.cos(lam - lam0))
    return x, y


def monuments() -> pd.DataFrame:
    """Return Hungary's nationally protected monuments with their EPSG:3035 position and cell key."""
    ids = set((REG / "national_ids.txt").read_text().split())
    rows = [r for r in csv.DictReader((REG / "markers.csv").open()) if r["id"] in ids]
    m = pd.DataFrame(rows).astype({"lat": float, "lon": float})
    m["x"], m["y"] = laea(m["lat"].to_numpy(), lon=m["lon"].to_numpy())
    m["key"] = list(zip(*(((m[c] // CELL_M) * CELL_M + CELL_M // 2).astype(int) for c in ("x", "y")), strict=True))
    return m


def cells(component: str) -> pd.DataFrame:
    """Return the Ortho cells of one component (U or E), indexed by cell centre."""
    parts = []
    for z in sorted(DL.glob(f"EGMS_L3_*_100km_{component}_2020_2025_1.zip")):
        with zipfile.ZipFile(z) as zf, tempfile.TemporaryDirectory() as tmp:
            parts.append(pd.read_csv(zf.extract(z.with_suffix(".csv").name, path=tmp), usecols=lambda k: k in COLS))
    c = pd.concat(parts, ignore_index=True)
    c["key"] = list(zip(c["easting"].round().astype(int), c["northing"].round().astype(int), strict=True))
    return c.drop_duplicates("key").set_index("key")[["mean_velocity", "mean_velocity_std"]]


def main() -> None:
    """Print the kill-criterion counts and write the monuments ranked by vertical velocity."""
    m = monuments()
    for comp in ("U", "E"):
        c = cells(comp).add_prefix(f"{comp}_")
        m = m.join(c, on="key")
    tiles = len(list(DL.glob("*_U_*.zip"))), len(list(DL.glob("*_E_*.zip")))
    has = m["U_mean_velocity"].notna()
    clear = has & (m["U_mean_velocity"].abs() > SIGMA * m["U_mean_velocity_std"])
    print(f"tiles U/E {tiles}; monuments {len(m)}; with a vertical cell {has.sum()} ({has.mean():.1%})")
    print(f"vertical velocity clear of {SIGMA} sigma: {clear.sum()}; kill: coverage under a third {has.mean() < 1 / 3}")
    print(f"vertical mm/yr over covered monuments: {m.loc[has, 'U_mean_velocity'].describe().round(2).to_dict()}")
    ranked = m[clear].sort_values("U_mean_velocity")
    keep = ["id", "name", "lat", "lon", "U_mean_velocity", "U_mean_velocity_std", "E_mean_velocity"]
    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    m.drop(columns=["key"]).to_csv(out / "hungary_monuments_egms.csv", index=False)
    print(ranked[keep].head(25).to_string(index=False))
    print(ranked[keep].tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
