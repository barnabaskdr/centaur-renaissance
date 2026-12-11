"""Replication of the difference test, frozen in probe.md before it runs, on the REACHES Yellow River Plain
May-September index against King et al. 2021's NTREND-assimilated May-August temperature, grid cell nearest Beijing.
Arguments: DL_DIR"""

import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from weather_memory.core.difference_test import ALPHA, BLOCK, PERMS
from weather_memory.core.memory_window_test import BOOT, CAP, NOTABLE, SEED, gaps, slope

FIRST, LAST = 1644, 1911  # the index's span; the tree-ring size is standardized over these years
BEIJING = (116.38, 39.92)  # the index's anchor, lon and lat


def load(dl: Path) -> pd.DataFrame:
    """One row per indexed summer with the King 2021 ensemble-mean temperature of the cell nearest Beijing."""
    d = netCDF4.Dataset(dl / "king2021-ensemble-mean-reconstruction.nc")
    lat, lon = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
    dist = (lat[:, None] - BEIJING[1]) ** 2 + ((lon[None, :] - BEIJING[0]) * np.cos(np.radians(BEIJING[1]))) ** 2
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    tree = pd.DataFrame({"year": np.asarray(d["time"][:]).astype(int), "t": np.asarray(d["T"][:, i, j], dtype=float)})
    tree = tree[(tree["year"] >= FIRST) & (tree["year"] <= LAST) & np.isfinite(tree["t"])]
    tree["z"] = (tree["t"] - tree["t"].mean()) / tree["t"].std()
    path = next(dl.glob("DOCU_CLIM_000804_V1.0_*.txt"))
    out = [
        {"year": int(f[8]), "month": 0, "index": float(f[16])}
        for f in (r.split() for r in path.read_text(encoding="latin-1").splitlines()[1:])
        if f[0] == "000804" and FIRST <= int(f[8]) <= LAST
    ]
    return pd.DataFrame(out).merge(tree[["year", "z"]], on="year")


def main() -> None:
    """Print the memory minus placebo slope, its paired bootstrap interval and its block-permutation p."""
    g = load(dl=Path(sys.argv[1])).sort_values("year").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    coef = np.polyfit(g["z"], g["index"], 3)
    res = (g["index"] - np.polyval(coef, g["z"])).to_numpy()
    lo_y, hi_y = int(g["year"].min()) + CAP, int(g["year"].max()) - CAP
    tested = ((g["year"] >= lo_y) & (g["year"] <= hi_y) & (g["z"].abs() >= NOTABLE)).to_numpy()
    t = g[tested].reset_index(drop=True)
    zs = g[["year", "month", "z"]]
    gm, gp = gaps(t, z_all=zs, future=False), gaps(t, z_all=zs, future=True)

    def diff(sr: np.ndarray, *, pick: np.ndarray) -> float:
        u = t.iloc[pick].assign(sr=sr[pick])
        return slope(u.assign(gap=gm[pick])) - slope(u.assign(gap=gp[pick]))

    sign = np.sign(t["z"].to_numpy())
    sr, every = sign * res[tested], np.arange(len(t))
    obs = diff(sr=sr, pick=every)
    boot = [diff(sr=sr, pick=rng.integers(0, len(t), len(t))) for _ in range(BOOT)]
    blocks = [np.arange(i, min(i + BLOCK, len(res))) for i in range(0, len(res), BLOCK)]
    null = []
    for _ in range(PERMS):
        perm = np.concatenate([blocks[k] for k in rng.permutation(len(blocks))])
        null.append(diff(sr=sign * res[perm][tested], pick=every))
    p = float((np.array(null) >= obs).mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"CN: summers {len(g)}, tested {len(t)}, memory minus placebo {obs:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), "
          f"block-permutation p {p:.4f} -> {'REPLICATES' if p < ALPHA else 'DOES NOT REPLICATE'}")  # fmt: skip


if __name__ == "__main__":
    main()
