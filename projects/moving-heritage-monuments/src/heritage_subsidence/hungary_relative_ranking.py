"""Frozen second milestone: rank Hungary's protected monuments by vertical motion relative to their surroundings, each
monument's Ortho cell minus the median of the cells 1-3 km away, against the same statistic at random cells nearby.
Run from the probe folder; no arguments."""

from pathlib import Path

import numpy as np
import pandas as pd

from heritage_subsidence.hungary_cells import CELL_M, cells, monuments

INNER_M, OUTER_M = 1000, 3000  # the ring excludes the monument's own town block and reaches its town's surroundings
MIN_RING = 100  # cells with a velocity in the ring, of about 2,500, before a relative velocity counts
NULL_CELLS, SEED = 20000, 20261124
FLAG_PCT = 0.5  # a monument is flagged when its relative velocity is below this percentile of the random cells'
OUT = Path("out")


def relative(grid: np.ndarray, *, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Each cell's velocity minus its ring median; NaN where the cell has none or the ring has under MIN_RING."""
    r = OUTER_M // CELL_M
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    dist = np.hypot(dx, dy) * CELL_M
    ring = (dist >= INNER_M) & (dist <= OUTER_M)
    pad = np.pad(grid, r, constant_values=np.nan)
    out = np.full(len(rows), np.nan)
    for i, (y, x) in enumerate(zip(rows, cols, strict=True)):
        v = pad[y + r, x + r]
        vals = pad[y : y + 2 * r + 1, x : x + 2 * r + 1][ring]
        vals = vals[np.isfinite(vals)]
        if np.isfinite(v) and len(vals) >= MIN_RING:
            out[i] = v - np.median(vals)
    return out


def main() -> None:
    """Print the flagged Hungarian monuments against the random-cell background and write the ranking CSV."""
    m = monuments()
    c = cells("U")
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
    # null: random covered cells within OUTER_M of some monument, so the background shares the monuments' settings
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
    print(f"monuments {len(m)}; with a relative velocity {has.sum()}; null cells {len(null)}")
    print(f"null relative mm/yr: {pd.Series(null).describe().round(2).to_dict()}")
    print(f"flag line ({FLAG_PCT} percentile of null) {line:.2f} mm/yr; flagged {len(flagged)} (expected by chance "
          f"{has.sum() * FLAG_PCT / 100:.0f})")  # fmt: skip
    keep = ["id", "name", "lat", "lon", "U", "rel"]
    m.drop(columns=["key", "row", "col"]).to_csv(OUT / "hungary_monuments_relative.csv", index=False)
    print(flagged[keep].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
