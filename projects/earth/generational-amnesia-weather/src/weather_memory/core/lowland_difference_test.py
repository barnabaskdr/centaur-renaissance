"""Difference test, frozen in probe.md before it runs, with the Alpine tree-ring size replaced by the nearest open
lowland oak δ18O chronology (lowland_oak_sizes): each region's index and test unchanged, only the size differs.
Arguments: DL_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weather_memory.core import difference_test as memory_diff
from weather_memory.core.difference_test import ALPHA, BLOCK, PERMS
from weather_memory.core.lowland_oak_sizes import size
from weather_memory.core.memory_window_test import BOOT, CAP, NOTABLE, SEED, gaps, slope
from weather_memory.replications import carpathian_basin as memory_hungary
from weather_memory.replications import low_countries as memory_lowcountries
from weather_memory.replications import wroclaw_zafra as memory_regions

PRIMARY = ("CZ", "DE", "HU", "LC")  # supported on lowland oak if at least 2 pass
SITE = {"CZ": "Cze", "DE": "Cze", "HU": "Lai", "LC": "Fon", "CH": "Cze", "HU any": "Lai", "WR": "Nie1"}


def index(dl: Path, region: str) -> pd.DataFrame:
    """The region's documentary summers as its own frozen script loads them, without their Alpine size."""
    if region in ("CZ", "DE", "CH"):
        d = memory_diff.load(dl=dl, col=5)
        d = d[d["country"] == region]
    elif region.startswith("HU"):
        d = memory_hungary.load(dl=dl, any_month=region == "HU any")
    elif region == "LC":
        d = memory_lowcountries.load(dl=dl)
    else:
        d = memory_regions.load(dl=dl, region="Wroclaw", any_month=False)
    return d[["year", "month", "index"]]


def test(g: pd.DataFrame) -> tuple[int, int, float, float, float, float]:
    """Summers, tested summers, memory minus placebo, its bootstrap interval and block-permutation p."""
    g = g.sort_values("year").reset_index(drop=True)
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
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return len(g), len(t), obs, float(lo), float(hi), float((np.array(null) >= obs).mean())


def main() -> None:
    """Print each region's result, the primary count and the verdict."""
    dl = Path(sys.argv[1])
    passed = 0
    for region, code in SITE.items():
        g = index(dl=dl, region=region).merge(size(dl=dl, code=code), on="year")
        n, k, obs, lo, hi, p = test(g)
        primary = region in PRIMARY
        passed += primary and p < ALPHA
        tag = f"{region} ({code}{'' if primary else ', reported only'})"
        print(f"{tag}: summers {n}, tested {k}, memory minus placebo {obs:+.4f} "
              f"(95% CI {lo:+.4f} to {hi:+.4f}), block-permutation p {p:.4f}")  # fmt: skip
    verdict = "SUPPORTED" if passed >= 2 else "NOT SUPPORTED"
    print(f"primary regions with p < {ALPHA}: {passed} of {len(PRIMARY)} -> {verdict} on lowland oak")


if __name__ == "__main__":
    main()
