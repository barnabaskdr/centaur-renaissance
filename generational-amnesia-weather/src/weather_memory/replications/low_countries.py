"""Replication of the difference test, frozen in probe.md before it runs, on van Engelen's Low Countries summer index
(KNMI nederland_wi_zo): memory minus forward-placebo slope against Büntgen 2011 tree-ring size, to 1705.
Arguments: DL_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weather_memory.core.difference_test import ALPHA, BLOCK, PERMS
from weather_memory.core.memory_window_test import BOOT, CAP, NOTABLE, SEED, gaps, slope
from weather_memory.core.tree_ring_window_test import FIRST, LAST

DOC_LAST = 1705  # van Engelen et al. 2001 classify summers from De Bilt-area instruments from 1706


def load(dl: Path) -> pd.DataFrame:
    """One row per documentary summer with a 1-9 May-September class (C_sum) and a tree-ring size."""
    lines = (dl / "buentgen2011europe.txt").read_text(encoding="latin-1").splitlines()
    rows = [r.split() for r in lines[next(i for i, r in enumerate(lines) if r.startswith("Year ")) + 1 :]]
    keep = [r for r in rows if len(r) == 9 and r[0].lstrip("-").isdigit()]
    tree = pd.DataFrame({"year": [int(r[0]) for r in keep], "t": [float(r[5]) for r in keep]})
    tree = tree[(tree["year"] >= FIRST) & (tree["year"] <= LAST)]
    tree["z"] = (tree["t"] - tree["t"].mean()) / tree["t"].std()
    out = []
    for r in (dl / "nederland_wi_zo.dat").read_text(encoding="latin-1").splitlines():
        f = [v.strip() for v in r.split(",")]
        if len(f) >= 3 and f[0].isdigit() and int(f[0]) <= DOC_LAST and f[2].isdigit():
            out.append({"year": int(f[0]), "month": 0, "index": float(f[2])})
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
    print(f"LC: summers {len(g)}, tested {len(t)}, memory minus placebo {obs:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), "
          f"block-permutation p {p:.4f} -> {'REPLICATES' if p < ALPHA else 'DOES NOT REPLICATE'}")  # fmt: skip


if __name__ == "__main__":
    main()
