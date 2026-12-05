"""Replication of the difference test, frozen in probe.md before it runs, on the REACHES Yellow River Plain
May-September index (Wang et al. 2018, via DOCU-CLIM) against Asia2k's tree-ring JJA cell at Beijing (Cook et al. 2013).
Arguments: DL_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weather_memory.core.difference_test import ALPHA, BLOCK, PERMS
from weather_memory.core.memory_window_test import BOOT, CAP, NOTABLE, SEED, gaps, slope

FIRST, LAST = 1644, 1911  # the index's span; the tree-ring size is standardized over these years
CELL = (116.25, 40.25)  # Asia2k grid cell holding Beijing, the index's anchor


def load(dl: Path) -> pd.DataFrame:
    """One row per indexed summer with its Asia2k size, columns numbered as asia2k-cru-xy.txt's rows."""
    xy = [r.split()[:2] for r in (dl / "asia2k-cru-xy.txt").read_text().splitlines() if r.strip()]
    col = next(i for i, (x, y) in enumerate(xy, start=1) if (float(x), float(y)) == CELL)
    lines = (dl / "asia2k-jja-temp-anom.txt").read_text().splitlines()
    head = next(i for i, r in enumerate(lines) if r.startswith("year"))
    rows = [r.split() for r in lines[head + 1 :] if r.strip()]
    tree = pd.DataFrame({"year": [int(r[0]) for r in rows], "t": [float(r[col]) for r in rows]})
    tree = tree[(tree["year"] >= FIRST) & (tree["year"] <= LAST) & (tree["t"] > -99)]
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
