"""Vet every flagged building in out/flagged_names.csv on its EGMS time series: STEADY when its cell's displacement
relative to the 1-3 km ring median sinks along a straight line and year after year, and its adjacent cells sink too.
Reads the 2020-2025 Ortho U and E tiles in dl/series/; writes out/flag_vetting.csv and prints the verdict counts.
Run from the probe folder; no arguments."""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from heritage_subsidence.hungary_cells import CELL_M, laea
from heritage_subsidence.hungary_relative_ranking import INNER_M, OUTER_M

TILES = Path("dl/series")
LINES = {"hu": -4.5, "nl": -5.30, "en": -6.30}  # each country's frozen flag line, mm/yr relative
MIN_R2 = 0.8  # straight-line fit of the relative displacement series
MIN_NEIGHBOURS = 3  # of the 8 adjacent cells, carrying a velocity
NEIGHBOUR_SHARE = 0.5  # the adjacent cells' median relative velocity reaches this share of the flag line


def _cells(comp: str, *, pts: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for z in sorted(TILES.glob(f"EGMS_L3_*_100km_{comp}_2020_2025_1.zip")):
        with zipfile.ZipFile(z) as zf, zf.open(z.with_suffix(".csv").name) as f:
            for ch in pd.read_csv(f, chunksize=100_000):
                e, n = ch["easting"].to_numpy()[:, None], ch["northing"].to_numpy()[:, None]
                d = np.hypot(e - pts["x"].to_numpy()[None, :], n - pts["y"].to_numpy()[None, :]).min(axis=1)
                parts.append(ch[d <= OUTER_M + CELL_M])
    c = pd.concat(parts, ignore_index=True)
    c["ex"], c["ny"] = c["easting"].round().astype(int), c["northing"].round().astype(int)
    return c.drop_duplicates(["ex", "ny"])


def _vet(c: pd.DataFrame, *, dates: list[str], x: float, y: float) -> dict:
    cx, cy = (x // CELL_M) * CELL_M + CELL_M // 2, (y // CELL_M) * CELL_M + CELL_M // 2
    d = np.hypot(c["ex"] - cx, c["ny"] - cy)
    core, ring, adj = c[d < 1], c[(d >= INNER_M) & (d <= OUTER_M)], c[(d >= 1) & (d <= CELL_M * 1.5)]
    if core.empty or len(ring) < 100:
        return {"cells": len(core), "ring": len(ring)}
    ring_med = ring["mean_velocity"].median()
    rel = core[dates].to_numpy()[0] - np.nanmedian(ring[dates].to_numpy(), axis=0)
    t = (pd.to_datetime(dates) - pd.Timestamp("2020-01-01")).days.to_numpy() / 365.25
    ok = np.isfinite(rel)
    slope, icept = np.polyfit(t[ok], rel[ok], 1)
    r2 = 1 - np.sum((rel[ok] - (slope * t[ok] + icept)) ** 2) / np.sum((rel[ok] - rel[ok].mean()) ** 2)
    years = pd.Series(rel).groupby([s[:4] for s in dates]).mean()
    per_year = pd.Series([s[:4] for s in dates]).value_counts()
    # full years only: 50 acquisitions, or 80% of the tile's median year where its cadence is sparser
    years = years[[y for y in years.index if per_year[y] >= min(50, 0.8 * per_year.median())]]
    adj_rel = adj["mean_velocity"].dropna() - ring_med
    return {"cells": len(core), "ring": len(ring), "rel_slope": slope, "r2": r2,
            "yearly": " ".join(f"{v:+.1f}" for v in years),
            "monotone": len(years) >= 2 and bool(np.all(np.diff(years) < 0)),
            "adj_n": len(adj_rel), "adj_rel": adj_rel.median() if len(adj_rel) else np.nan}  # fmt: skip


def main() -> None:
    """Write out/flag_vetting.csv with each flagged building's series verdict."""
    f = pd.read_csv("out/flagged_names.csv")
    f["x"], f["y"] = laea(f["lat"].to_numpy(), lon=f["lon"].to_numpy())
    rows = []
    cu, ce = _cells("U", pts=f), _cells("E", pts=f)
    dates = [c for c in cu.columns if c[:2] == "20" and c.isdigit()]
    for r in f.to_dict("records"):
        v = _vet(cu, dates=dates, x=r["x"], y=r["y"])
        e = ce[
            (ce["ex"] == (r["x"] // CELL_M) * CELL_M + CELL_M // 2)
            & (ce["ny"] == (r["y"] // CELL_M) * CELL_M + CELL_M // 2)
        ]
        v["east_mm_yr"] = e["mean_velocity"].iloc[0] if len(e) else np.nan
        line = LINES[r["country"]]
        v["steady"] = bool(v.get("r2", 0) >= MIN_R2 and v.get("monotone"))
        v["adj_agree"] = bool(v.get("adj_n", 0) >= MIN_NEIGHBOURS and v.get("adj_rel", 0) <= NEIGHBOUR_SHARE * line)
        v["verdict"] = "STEADY" if v["steady"] and v["adj_agree"] else "DROP"
        keep = ("country", "register", "name", "place", "rel_mm_yr", "lat", "lon")
        rows.append({k: r[k] for k in keep} | v)
    out = pd.DataFrame(rows)
    out.to_csv("out/flag_vetting.csv", index=False, float_format="%.3f")
    print(out.groupby(["country", "verdict"]).size().to_string())
    print(
        f"steady but neighbours disagree {(out['steady'] & ~out['adj_agree']).sum()}; "
        f"neighbours agree but not steady {(~out['steady'] & out['adj_agree']).sum()}"
    )


if __name__ == "__main__":
    main()
