"""Memory-window test, frozen in probe.md before it runs: do documentary temperature indices rate an anomaly as more
extreme when no comparable month occurred for longer? The signed calibration residual of notable months is regressed on
log years since the last comparable month (capped at CAP), with a year term, a future-gap placebo and a year-block
bootstrap. Arguments: DL_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
COUNTRIES = ("CZ", "CH")
FIRST_YEAR, START = 1760, 1780  # instrumental start; tested months begin here so a gap can reach 20 years
NOTABLE = 1.0  # |standardized instrumental anomaly| a tested month must reach
CAP = 20  # years; a gap reaching it is censored there, and tested months need CAP years of record on each side
BOOT, SEED = 2000, 20261124


def load(dl: Path) -> pd.DataFrame:
    """One row per year, month and country with an index and an instrumental value."""
    out = []
    for i, m in enumerate(MONTHS):
        d = pd.read_csv(dl / f"dobrovolny2010temperature-{m}-noaa.txt", sep="\t", comment="#")
        d = d[d["INSTR"].notna() & (d["age_CE"] >= FIRST_YEAR)]
        z = (d["INSTR"] - d["INSTR"].mean()) / d["INSTR"].std()  # per calendar month, over the instrumental overlap
        for c in COUNTRIES:
            ok = d[f"{c}.ind"].notna()
            out.append(pd.DataFrame({"country": c, "month": i, "year": d["age_CE"][ok], "z": z[ok],
                                     "index": d[f"{c}.ind"][ok]}))  # fmt: skip
    return pd.concat(out, ignore_index=True)


def gaps(g: pd.DataFrame, *, z_all: pd.DataFrame, future: bool) -> np.ndarray:
    """Years to the nearest earlier (placebo: later) same-month, same-sign anomaly at least as large, capped at CAP."""
    out = []
    for month, year, z in zip(g["month"], g["year"], g["z"], strict=True):
        s = z_all[z_all["month"] == month]
        hit = s[(np.sign(s["z"]) == np.sign(z)) & (s["z"].abs() >= abs(z))]
        hit = (
            hit[(hit["year"] > year) & (hit["year"] <= year + CAP)]
            if future
            else hit[(hit["year"] < year) & (hit["year"] >= year - CAP)]
        )
        out.append(CAP if hit.empty else abs(year - (hit["year"].min() if future else hit["year"].max())))
    return np.array(out, float)


def slope(t: pd.DataFrame) -> float:
    """OLS coefficient of log gap in sign(z) * residual ~ log gap + |z| + year."""
    x = np.column_stack([np.ones(len(t)), np.log(t["gap"]), t["z"].abs(), t["year"] - t["year"].mean()])
    return float(np.linalg.lstsq(x, t["sr"], rcond=None)[0][1])


def main() -> None:
    """Print, per country and for the placebo, the slope, its 95% bootstrap interval and the sample size."""
    d = load(Path(sys.argv[1]))
    rng = np.random.default_rng(SEED)
    for c in COUNTRIES:
        g = d[d["country"] == c].copy()
        coef = np.polyfit(g["z"], g["index"], 3)  # cubic: the scale saturates at +-3
        g["sr"] = np.sign(g["z"]) * (g["index"] - np.polyval(coef, g["z"]))
        z_all = d[d["country"] == c][["year", "month", "z"]]
        t = g[
            (g["year"] >= max(START, FIRST_YEAR + CAP))
            & (g["year"] <= g["year"].max() - CAP)
            & (g["z"].abs() >= NOTABLE)
        ]
        r2 = 1 - np.var(g["index"] - np.polyval(coef, g["z"])) / np.var(g["index"])
        print(f"{c}: {len(g)} months with index and instruments, calibration R2 {r2:.3f}; {len(t)} notable tested")
        for name, fut in (("memory", False), ("placebo", True)):
            u = t.assign(gap=gaps(t, z_all=z_all, future=fut))
            years = u["year"].unique()
            boot = []
            for _ in range(BOOT):
                pick = rng.choice(years, len(years))
                boot.append(slope(pd.concat([u[u["year"] == y] for y in pick])))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(
                f"  {name}: n {len(u)}, slope {slope(u):+.4f} index units per log year, 95% CI {lo:+.4f} to {hi:+.4f}"
            )


if __name__ == "__main__":
    main()
