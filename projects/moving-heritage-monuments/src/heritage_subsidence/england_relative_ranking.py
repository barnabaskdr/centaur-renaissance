"""Frozen fourth milestone: the Hungarian ranking's ring, background and flag line, unchanged, on Historic England's
listed buildings (NHLE points, england_register_fetch) and the 2020-2025 Ortho vertical tiles in dl_en/.
Run from the probe folder; no arguments."""

import csv
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from heritage_subsidence.hungary_cells import CELL_M, COLS, laea
from heritage_subsidence.hungary_relative_ranking import FLAG_PCT, NULL_CELLS, OUTER_M, SEED, relative

DL = Path("dl_en")
REG = Path("dl/nhle/points.csv")
OUT = Path("out")


def monuments() -> pd.DataFrame:
    """Each listed-building point with its Ortho cell key."""
    m = pd.DataFrame(list(csv.DictReader(REG.open()))).astype({"lat": float, "lon": float})
    m["x"], m["y"] = laea(m["lat"].to_numpy(), lon=m["lon"].to_numpy())
    m["key"] = list(zip(*(((m[c] // CELL_M) * CELL_M + CELL_M // 2).astype(int) for c in ("x", "y")), strict=True))
    return m


def cells() -> pd.DataFrame:
    """Vertical Ortho cells from every U tile in DL, keyed by cell centre."""
    parts = []
    for z in sorted(DL.glob("EGMS_L3_*_100km_U_2020_2025_1.zip")):
        with zipfile.ZipFile(z) as zf, tempfile.TemporaryDirectory() as tmp:
            parts.append(pd.read_csv(zf.extract(z.with_suffix(".csv").name, path=tmp), usecols=lambda k: k in COLS))
    c = pd.concat(parts, ignore_index=True)
    c["key"] = list(zip(c["easting"].round().astype(int), c["northing"].round().astype(int), strict=True))
    return c.drop_duplicates("key").set_index("key")[["mean_velocity", "mean_velocity_std"]]


def main() -> None:
    """Print the flagged English listed buildings against the random-cell background and write the ranking CSV."""
    m, c = monuments(), cells()
    xs, ys = np.array([k[0] for k in c.index]), np.array([k[1] for k in c.index])
    x0, y1 = xs.min(), ys.max()
    grid = np.full(((y1 - ys.min()) // CELL_M + 1, (xs.max() - x0) // CELL_M + 1), np.nan)
    grid[(y1 - ys) // CELL_M, (xs - x0) // CELL_M] = c["mean_velocity"].to_numpy()
    mx, my = np.array([k[0] for k in m["key"]]), np.array([k[1] for k in m["key"]])
    inside = (mx >= x0) & (mx <= xs.max()) & (my >= ys.min()) & (my <= y1)
    m = m[inside].copy()
    m["row"], m["col"] = (y1 - my[inside]) // CELL_M, (mx[inside] - x0) // CELL_M
    m["U"] = grid[m["row"], m["col"]]
    m["rel"] = relative(grid=grid, rows=m["row"].to_numpy(), cols=m["col"].to_numpy())
    rng = np.random.default_rng(SEED)
    near = np.zeros_like(grid, dtype=bool)
    r = OUTER_M // CELL_M
    for y, x in zip(m["row"], m["col"], strict=True):
        near[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1] = True
    ny, nx = np.nonzero(near & np.isfinite(grid))
    pick = rng.choice(len(ny), size=NULL_CELLS, replace=False)
    null = relative(grid=grid, rows=ny[pick], cols=nx[pick])
    null = null[np.isfinite(null)]
    line = float(np.percentile(null, FLAG_PCT))
    has = m["rel"].notna()
    flagged = m[m["rel"] < line].sort_values("rel")
    print(f"tiles {len(list(DL.glob('*_U_*.zip')))}; monuments {len(m)}; with a cell {m['U'].notna().sum()}; "
          f"with a relative velocity {has.sum()}; null cells {len(null)}")  # fmt: skip
    print(f"null relative mm/yr: {pd.Series(null).describe().round(2).to_dict()}")
    print(f"flag line ({FLAG_PCT} percentile of null) {line:.2f} mm/yr; flagged {len(flagged)} (expected by chance "
          f"{has.sum() * FLAG_PCT / 100:.0f})")  # fmt: skip
    m.drop(columns=["key", "row", "col"]).to_csv(OUT / "england_monuments_relative.csv", index=False)
    print(flagged[["id", "lat", "lon", "U", "rel"]].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
