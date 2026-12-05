"""Difference test, frozen in probe.md before it runs: is the tree-ring memory slope larger than its forward placebo on
the same summers? Memory minus placebo slope per country, with a paired summer bootstrap and a null from residuals
permuted in 10-summer blocks, which keeps their runs but breaks any tie to the gaps.
Arguments: DL_DIR COLUMN   (COLUMN 5: Büntgen 2011 JJA, the primary; 8: Büntgen 2006 Alps, reported)"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weather_memory.core.memory_window_test import BOOT, CAP, NOTABLE, SEED, gaps, slope
from weather_memory.core.tree_ring_window_test import COUNTRIES, FIRST, LAST, SUMMER

PERMS, BLOCK, ALPHA = 2000, 10, 0.05


def load(dl: Path, *, col: int) -> pd.DataFrame:
    """memory_trees.load with the size taken from COLUMN of the Büntgen file."""
    lines = (dl / "buentgen2011europe.txt").read_text(encoding="latin-1").splitlines()
    rows = [r.split() for r in lines[next(i for i, r in enumerate(lines) if r.startswith("Year ")) + 1 :]]
    keep = [r for r in rows if len(r) == 9 and r[0].lstrip("-").isdigit()]
    tree = pd.DataFrame({"year": [int(r[0]) for r in keep], "t": [float(r[col]) for r in keep]})
    tree = tree[(tree["year"] >= FIRST) & (tree["year"] <= LAST)]
    tree["z"] = (tree["t"] - tree["t"].mean()) / tree["t"].std()
    idx = [pd.read_csv(dl / f"dobrovolny2010temperature-{m}-noaa.txt", sep="\t", comment="#") for m in SUMMER]
    out = []
    for c in COUNTRIES:
        s = pd.concat([d.set_index("age_CE")[f"{c}.ind"] for d in idx], axis=1).dropna()
        out.append(pd.DataFrame({"country": c, "month": 0, "year": s.index, "index": s.mean(axis=1).to_numpy()}))
    return pd.concat(out, ignore_index=True).merge(tree[["year", "z"]], on="year")


def main() -> None:
    """Print per country the memory minus placebo slope, its paired bootstrap interval and its block-permutation p."""
    d = load(dl=Path(sys.argv[1]), col=int(sys.argv[2]))
    rng = np.random.default_rng(SEED)
    passed = 0
    for c in COUNTRIES:
        g = d[d["country"] == c].sort_values("year").reset_index(drop=True)
        coef = np.polyfit(g["z"], g["index"], 3)
        res = (g["index"] - np.polyval(coef, g["z"])).to_numpy()
        lo_y, hi_y = int(g["year"].min()) + CAP, int(g["year"].max()) - CAP
        tested = ((g["year"] >= lo_y) & (g["year"] <= hi_y) & (g["z"].abs() >= NOTABLE)).to_numpy()
        t = g[tested].reset_index(drop=True)
        zs = g[["year", "month", "z"]]
        gm, gp = gaps(t, z_all=zs, future=False), gaps(t, z_all=zs, future=True)

        def diff(sr: np.ndarray, *, pick: np.ndarray) -> float:
            u = t.iloc[pick].assign(sr=sr[pick])  # noqa: B023 in-loop use
            return slope(u.assign(gap=gm[pick])) - slope(u.assign(gap=gp[pick]))  # noqa: B023 in-loop use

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
        passed += p < ALPHA
        print(f"{c}: n {len(t)}, memory minus placebo {obs:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), "
              f"block-permutation p {p:.4f}, null mean {np.mean(null):+.4f}")  # fmt: skip
    print(f"countries with p < {ALPHA}: {passed} of {len(COUNTRIES)}; supported if at least 2")


if __name__ == "__main__":
    main()
