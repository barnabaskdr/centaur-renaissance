"""Replication of the difference test, frozen in probe.md before it runs, on DOCU-CLIM's Wroclaw and Zafra monthly
indices: June-August memory minus placebo slope against Büntgen 2011 size, documentary summers only.
Arguments: DL_DIR REGION [--any] (--any: mean of the summer months on record, reported only)"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weather_memory.core.difference_test import ALPHA, BLOCK, PERMS
from weather_memory.core.memory_window_test import BOOT, CAP, NOTABLE, SEED, gaps, slope
from weather_memory.core.tree_ring_window_test import FIRST, LAST

# DOCU-CLIM series ids for June, July, August, and the last documentary summer
REGIONS = {
    "Wroclaw": ({6: "000527", 7: "000528", 8: "000529"}, 1790),  # Breslau's continuous instruments start in 1791
    "Zafra": ({6: "001086", 7: "001087", 8: "001088"}, 1837),  # the index ends in 1837, all documentary
}


def load(dl: Path, *, region: str, any_month: bool) -> pd.DataFrame:
    """One row per documentary summer (all three June-August months, or any with --any) and a tree-ring size."""
    lines = (dl / "buentgen2011europe.txt").read_text(encoding="latin-1").splitlines()
    rows = [r.split() for r in lines[next(i for i, r in enumerate(lines) if r.startswith("Year ")) + 1 :]]
    keep = [r for r in rows if len(r) == 9 and r[0].lstrip("-").isdigit()]
    tree = pd.DataFrame({"year": [int(r[0]) for r in keep], "t": [float(r[5]) for r in keep]})
    tree = tree[(tree["year"] >= FIRST) & (tree["year"] <= LAST)]
    tree["z"] = (tree["t"] - tree["t"].mean()) / tree["t"].std()
    files, doc_last = REGIONS[region]
    vals: dict[int, list[float]] = {}
    for month, sid in files.items():
        path = next(dl.glob(f"DOCU_CLIM_{sid}_V1.0_*.txt"))
        for r in path.read_text(encoding="latin-1").splitlines()[1:]:
            f = r.split()
            if f[0] == sid and int(f[9]) == month and int(f[8]) <= doc_last:
                vals.setdefault(int(f[8]), []).append(float(f[16]))
    out = [{"year": y, "month": 0, "index": float(np.mean(v))} for y, v in vals.items() if any_month or len(v) == 3]
    return pd.DataFrame(out).merge(tree[["year", "z"]], on="year")


def main() -> None:
    """Print the memory minus placebo slope, its paired bootstrap interval and its block-permutation p."""
    g = (
        load(dl=Path(sys.argv[1]), region=sys.argv[2], any_month="--any" in sys.argv)
        .sort_values("year")
        .reset_index(drop=True)
    )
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
    tag = sys.argv[2] + (" any" if "--any" in sys.argv else "")
    print(f"{tag}: summers {len(g)}, tested {len(t)}, memory minus placebo {obs:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), "
          f"block-permutation p {p:.4f} -> {'REPLICATES' if p < ALPHA else 'DOES NOT REPLICATE'}")  # fmt: skip


if __name__ == "__main__":
    main()
