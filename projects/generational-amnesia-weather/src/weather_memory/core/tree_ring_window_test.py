"""Memory-window test back to 1500, frozen in probe.md before it runs: the refrozen memory_window_test design with
summers as units, Buentgen et al. 2011 tree-ring June-August temperature as the size, and each country's June-August
mean index.
Arguments: DL_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weather_memory.core.memory_window_test import BOOT, CAP, NOTABLE, SEED, gaps, slope

COUNTRIES = ("DE", "CH", "CZ")
SUMMER = ("jun", "jul", "aug")
FIRST, LAST = 1500, 1854  # the indices' span; the tree-ring size is standardized over these years


def load(dl: Path) -> pd.DataFrame:
    """One row per summer and country with all three monthly indices and a tree-ring temperature."""
    lines = (dl / "buentgen2011europe.txt").read_text(encoding="latin-1").splitlines()
    rows = [r.split() for r in lines[next(i for i, r in enumerate(lines) if r.startswith("Year ")) + 1 :]]
    keep = [r for r in rows if len(r) == 9 and r[0].lstrip("-").isdigit()]
    tree = pd.DataFrame({"year": [int(r[0]) for r in keep], "t": [float(r[5]) for r in keep]})
    tree = tree[(tree["year"] >= FIRST) & (tree["year"] <= LAST)]
    tree["z"] = (tree["t"] - tree["t"].mean()) / tree["t"].std()
    idx = [pd.read_csv(dl / f"dobrovolny2010temperature-{m}-noaa.txt", sep="\t", comment="#") for m in SUMMER]
    out = []
    for c in COUNTRIES:
        s = pd.concat([d.set_index("age_CE")[f"{c}.ind"] for d in idx], axis=1).dropna()
        out.append(pd.DataFrame({"country": c, "month": 0, "year": s.index, "index": s.mean(axis=1).to_numpy()}))
    return pd.concat(out, ignore_index=True).merge(tree[["year", "z"]], on="year")


def main() -> None:
    """Print, per country and for the placebo, the slope, its 95% bootstrap interval and the sample size."""
    d = load(Path(sys.argv[1]))
    rng = np.random.default_rng(SEED)
    for c in COUNTRIES:
        g = d[d["country"] == c].copy()
        coef = np.polyfit(g["z"], g["index"], 3)
        g["sr"] = np.sign(g["z"]) * (g["index"] - np.polyval(coef, g["z"]))
        r2 = 1 - np.var(g["index"] - np.polyval(coef, g["z"])) / np.var(g["index"])
        lo_y, hi_y = int(g["year"].min()) + CAP, int(g["year"].max()) - CAP
        t = g[(g["year"] >= lo_y) & (g["year"] <= hi_y) & (g["z"].abs() >= NOTABLE)]
        print(f"{c}: {len(g)} summers {g['year'].min()}-{g['year'].max()}, calibration R2 {r2:.3f}; "
              f"{len(t)} notable tested {lo_y}-{hi_y}")  # fmt: skip
        for name, fut in (("memory", False), ("placebo", True)):
            u = t.assign(gap=gaps(t, z_all=g[["year", "month", "z"]], future=fut)).reset_index(drop=True)
            boot = [slope(u.iloc[rng.integers(0, len(u), len(u))]) for _ in range(BOOT)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(
                f"  {name}: n {len(u)}, slope {slope(u):+.4f} index units per log year, 95% CI {lo:+.4f} to {hi:+.4f}"
            )


if __name__ == "__main__":
    main()
