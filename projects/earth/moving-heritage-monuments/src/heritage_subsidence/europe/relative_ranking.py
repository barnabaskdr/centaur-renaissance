"""Frozen fifth milestone: the Hungarian ranking's ring, background and flag line, unchanged in rule, run country by
country on the Wikidata heritage points (europe.register_fetch) over the 2020-2025 Ortho vertical tiles in dl/eu/
and dl/series/. Each country's grid is split into blocks of touching tiles so a far island needs no grid between.
Run from the probe folder; no arguments."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from heritage_subsidence.flag_vetting import MIN_NEIGHBOURS, NEIGHBOUR_SHARE
from heritage_subsidence.hungary_cells import CELL_M, COLS, laea
from heritage_subsidence.hungary_relative_ranking import FLAG_PCT, NULL_CELLS, OUTER_M, SEED, relative

TILE_DIRS = (Path("dl/eu"), Path("dl/series"))
CACHE = Path("dl/eu/cells")
TILE_M = 100_000
OUT = Path("out")


def _tile_cells(tile: str) -> pd.DataFrame | None:
    cached = CACHE / f"{tile}.npz"
    if cached.exists():
        with np.load(cached) as a:
            return pd.DataFrame({k: a[k] for k in COLS})
    for d in TILE_DIRS:
        z = d / f"EGMS_L3_{tile}_100km_U_2020_2025_1.zip"
        if z.exists():
            with zipfile.ZipFile(z) as zf:
                c = pd.read_csv(io.BytesIO(zf.read(z.with_suffix(".csv").name)), usecols=lambda k: k in COLS)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez(cached, **{k: c[k].to_numpy() for k in COLS})
            return c
    return None


def _blocks(tiles: set[tuple[int, int]]) -> list[set[tuple[int, int]]]:
    left, out = set(tiles), []
    while left:
        stack, block = [left.pop()], set()
        while stack:
            e, n = stack.pop()
            block.add((e, n))
            for nb in ((e + de, n + dn) for de in (-1, 0, 1) for dn in (-1, 0, 1)):
                if nb in left:
                    left.remove(nb)
                    stack.append(nb)
        out.append(block)
    return out


def _grid(block: set[tuple[int, int]]) -> tuple[np.ndarray, int, int] | None:
    parts = [c for e, n in sorted(block) if (c := _tile_cells(f"E{e:02d}N{n:02d}")) is not None]
    if not parts:
        return None
    c = pd.concat(parts, ignore_index=True)
    xs, ys = c["easting"].round().astype(int).to_numpy(), c["northing"].round().astype(int).to_numpy()
    x0, y1 = xs.min(), ys.max()
    grid = np.full(((y1 - ys.min()) // CELL_M + 1, (xs.max() - x0) // CELL_M + 1), np.nan, dtype=np.float32)
    grid[(y1 - ys) // CELL_M, (xs - x0) // CELL_M] = c["mean_velocity"].to_numpy()
    return grid, x0, y1


def _adjacent(grid: np.ndarray, *, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pad = np.pad(grid, 1, constant_values=np.nan)
    nb = np.stack([pad[rows + 1 + dy, cols + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx], axis=1)
    n = np.isfinite(nb).sum(axis=1)
    med = np.full(len(rows), np.nan)
    med[n > 0] = np.nanmedian(nb[n > 0], axis=1)
    return n, med


def rank(m: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return one country's points with U and rel, and its null relative velocities."""
    kx, ky = (m["x"] // CELL_M) * CELL_M + CELL_M // 2, (m["y"] // CELL_M) * CELL_M + CELL_M // 2
    tiles = {(int(e), int(n)) for dx in (-OUTER_M, 0, OUTER_M) for dy in (-OUTER_M, 0, OUTER_M)
             for e, n in zip((m["x"] + dx) // TILE_M, (m["y"] + dy) // TILE_M, strict=True)}  # fmt: skip
    m = m.assign(U=np.nan, rel=np.nan, adj_n=0, adj_med=np.nan)
    grids, near_cells = [], []
    for block in _blocks(tiles):
        g = _grid(block)
        if g is None:
            continue
        grid, x0, y1 = g
        rows, cols = ((y1 - ky) // CELL_M).to_numpy(dtype=int), ((kx - x0) // CELL_M).to_numpy(dtype=int)
        own = [(int(e), int(n)) in block for e, n in zip(m["x"] // TILE_M, m["y"] // TILE_M, strict=True)]
        inside = np.array(own) & (rows >= 0) & (rows < grid.shape[0]) & (cols >= 0) & (cols < grid.shape[1])
        idx = m.index[inside]
        m.loc[idx, "U"] = grid[rows[inside], cols[inside]]
        m.loc[idx, "rel"] = relative(grid=grid, rows=rows[inside], cols=cols[inside])
        m.loc[idx, "adj_n"], m.loc[idx, "adj_med"] = _adjacent(grid, rows=rows[inside], cols=cols[inside])
        near = np.zeros_like(grid, dtype=bool)
        r = OUTER_M // CELL_M
        for y, x in zip(rows[inside], cols[inside], strict=True):
            near[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1] = True
        ny, nx = np.nonzero(near & np.isfinite(grid))
        grids.append(grid)
        near_cells.append((ny, nx))
    sizes = np.array([len(ny) for ny, _ in near_cells])
    if not sizes.sum():
        return m, np.array([])
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(sizes.sum(), size=min(NULL_CELLS, sizes.sum()), replace=False))
    bounds, null = np.concatenate([[0], np.cumsum(sizes)]), []
    for b, (grid, (ny, nx)) in enumerate(zip(grids, near_cells, strict=True)):
        p = pick[(pick >= bounds[b]) & (pick < bounds[b + 1])] - bounds[b]
        null.append(relative(grid=grid, rows=ny[p], cols=nx[p]))
    null = np.concatenate(null)
    return m, null[np.isfinite(null)]


def main() -> None:
    """Rank every covered country's heritage points and write the ranking CSV and per-country summary."""
    pts = pd.read_csv("dl/wikidata/points.csv", keep_default_na=False, dtype={"label": str, "designations": str})
    pts["x"], pts["y"] = laea(pts["lat"].to_numpy(), lon=pts["lon"].to_numpy())
    ranked, summary = [], []
    for cc, m in pts.groupby("country"):
        m, null = rank(m.reset_index(drop=True))
        has = m["rel"].notna()
        line = float(np.percentile(null, FLAG_PCT)) if len(null) else np.nan
        m["line"], m["flagged"] = line, m["rel"] < line
        # flag_vetting's neighbour test, on velocities alone: the ring median is U - rel
        m["adj_rel"] = m["adj_med"] - (m["U"] - m["rel"])
        m["adj_agree"] = (m["adj_n"] >= MIN_NEIGHBOURS) & (m["adj_rel"] <= NEIGHBOUR_SHARE * line)
        ranked.append(m)
        summary.append({"country": cc, "points": len(m), "with_cell": int(m["U"].notna().sum()),
                        "with_rel": int(has.sum()), "null": len(null), "line": line,
                        "flagged": int(m["flagged"].sum()), "expected": has.sum() * FLAG_PCT / 100,
                        "flagged_adj_agree": int((m["flagged"] & m["adj_agree"]).sum())})  # fmt: skip
        print(f"🏛️ {cc}: {summary[-1]}", flush=True)
    pd.concat(ranked).drop(columns=["x", "y"]).to_csv(OUT / "europe_monuments_relative.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "relative_eu.csv", index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
