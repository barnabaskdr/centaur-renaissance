"""Vet the flags of out/europe_monuments_relative.csv by flag_vetting's rule. A flag whose neighbours fail its test
(computed in the ranking) is dropped unread; the rest are read tile by tile, keeping only CSV lines within their
rings, and fitted with flag_vetting's series test. Writes out/europe_flag_vetting.csv. Run from the probe folder."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from heritage_subsidence.europe.relative_ranking import TILE_DIRS, TILE_M
from heritage_subsidence.flag_vetting import MIN_R2, _vet
from heritage_subsidence.hungary_cells import CELL_M, laea
from heritage_subsidence.hungary_relative_ranking import OUTER_M

REACH = OUTER_M + CELL_M


def _zip(tile: tuple[int, int]) -> Path | None:
    name = f"EGMS_L3_E{tile[0]:02d}N{tile[1]:02d}_100km_U_2020_2025_1.zip"
    return next((d / name for d in TILE_DIRS if (d / name).exists()), None)


def _ring_rows(z: Path, *, x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    with zipfile.ZipFile(z) as zf, zf.open(z.with_suffix(".csv").name) as f:
        text = io.TextIOWrapper(f)
        head = text.readline().rstrip("\n").split(",")
        ie, iN = head.index("easting"), head.index("northing")
        keep = [",".join(head)]
        for line in text:
            p = line.split(",", iN + 1)
            e, n = float(p[ie]), float(p[iN])
            if np.any((np.abs(x - e) <= REACH) & (np.abs(y - n) <= REACH)):
                keep.append(line.rstrip("\n"))
    c = pd.read_csv(io.StringIO("\n".join(keep)))
    c["ex"], c["ny"] = c["easting"].round().astype(int), c["northing"].round().astype(int)
    return c


def main() -> None:
    """Write out/europe_flag_vetting.csv with each European flag's verdict."""
    r = pd.read_csv("out/europe_monuments_relative.csv", keep_default_na=False, na_values=[""])
    f = r[r["flagged"]].copy()
    f["x"], f["y"] = laea(f["lat"].to_numpy(), lon=f["lon"].to_numpy())
    f["tile"] = list(zip((f["x"] // TILE_M).astype(int), (f["y"] // TILE_M).astype(int), strict=True))
    read = f[f["adj_agree"]]
    print(
        f"🔎 {len(f)} flags; {len(read)} with agreeing neighbours to read in {read['tile'].nunique()} tiles", flush=True
    )
    rows = []
    for tile, g in read.groupby("tile"):
        x, y = g["x"].to_numpy(), g["y"].to_numpy()
        tiles = {(int(e), int(n)) for dx in (-REACH, 0, REACH) for dy in (-REACH, 0, REACH)
                 for e, n in zip((x + dx) // TILE_M, (y + dy) // TILE_M, strict=True)}  # fmt: skip
        parts = [_ring_rows(z, x=x, y=y) for t in sorted(tiles) if (z := _zip(t))]
        c = pd.concat(parts, ignore_index=True).drop_duplicates(["ex", "ny"])
        dates = [k for k in c.columns if k[:2] == "20" and k.isdigit()]
        for rec, xi, yi in zip(g.to_dict("records"), x, y, strict=True):
            v = _vet(c, dates=dates, x=xi, y=yi)
            v["steady"] = bool(v.get("r2", 0) >= MIN_R2 and v.get("monotone"))
            rows.append({k: rec[k] for k in ("qid", "country", "label", "lat", "lon", "rel", "line")} | v)
        print(f"  {tile}: {len(g)} read", flush=True)
    out = f[~f["adj_agree"]][["qid", "country", "label", "lat", "lon", "rel", "line", "adj_n", "adj_rel"]]
    out = pd.concat([pd.DataFrame(rows), out.assign(steady=np.nan)], ignore_index=True)
    out["verdict"] = np.where(out["steady"].eq(True), "STEADY", "DROP")
    out.to_csv("out/europe_flag_vetting.csv", index=False, float_format="%.3f")
    print(out.groupby(["country", "verdict"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
