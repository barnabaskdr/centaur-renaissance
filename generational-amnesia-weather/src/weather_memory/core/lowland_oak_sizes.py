"""Lowland oak δ18O sizes for the difference test: the Czech oak chronology built from Büntgen et al. 2021's raw
non-pooled samples, and Treydte et al. 2023's site chronologies. Run alone, it prints each series' skill against the
Central European instrumental June-August mean, without reading any documentary index.
Arguments: DL_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weather_memory.core.tree_ring_window_test import FIRST, LAST

MIN_TREES = 3  # samples needed for a Czech chronology year
SITES = {
    "Cze": "Czech oak (Büntgen 2021)",
    "Lai": "Lainzer Tiergarten",
    "Fon": "Fontainebleau",
    "Nie1": "Niepołomice",
}  # the file labels its 1629- series Nie1


def czech(dl: Path) -> pd.DataFrame:
    """Yearly mean of each sample's deviation from its own mean, the network's Cze construction, from MIN_TREES up."""
    raw = pd.read_csv(dl / "buntgen2021d18o-noaa.txt", sep="\t", comment="#").set_index("Year")
    dev = raw - raw.mean()
    n = dev.notna().sum(axis=1)
    return pd.DataFrame({"year": dev.index, "d18o": dev.mean(axis=1).to_numpy(), "n": n.to_numpy()})[
        n.to_numpy() >= MIN_TREES
    ]


def site(dl: Path, *, code: str) -> pd.DataFrame:
    """One Treydte et al. 2023 site chronology, per mil, years with a value (the file repeats its 1600 row)."""
    net = pd.read_csv(dl / "treydte2023-d18o-network.txt", sep="\t", comment="#", na_values="NA")
    return net[["Year_CE", code]].drop_duplicates().dropna().rename(columns={"Year_CE": "year", code: "d18o"})


def size(dl: Path, *, code: str) -> pd.DataFrame:
    """Standardised δ18O over FIRST-LAST as z, positive for an enriched (hot, dry) summer."""
    s = czech(dl) if code == "Cze" else site(dl, code=code)
    s = s[(s["year"] >= FIRST) & (s["year"] <= LAST)].copy()
    s["z"] = (s["d18o"] - s["d18o"].mean()) / s["d18o"].std()
    return s[["year", "z"]]


def main() -> None:
    """Print span, depth and correlation with instrumental JJA (1760-2000) for each candidate."""
    dl = Path(sys.argv[1])
    jja = [
        pd.read_csv(dl / f"dobrovolny2010temperature-{m}-noaa.txt", sep="\t", comment="#")
        for m in ("jun", "jul", "aug")
    ]
    ins = pd.concat([d.set_index("age_CE")["INSTR"] for d in jja], axis=1).dropna().mean(axis=1)
    ins = ins[(ins.index >= 1760) & (ins.index <= 2000)]
    c = czech(dl)
    for lo in range(1500, 1855, 50):
        k = c[(c["year"] >= lo) & (c["year"] < lo + 50)]
        print(f"Cze {lo}-{lo + 49}: years {len(k)}, median trees {k['n'].median() if len(k) else 0}")
    for code, name in SITES.items():
        s = czech(dl) if code == "Cze" else site(dl, code=code)
        m = s.set_index("year")["d18o"].reindex(ins.index).dropna()
        r = np.corrcoef(m.to_numpy(), ins.reindex(m.index).to_numpy())[0, 1]
        inside = s[(s["year"] >= FIRST) & (s["year"] <= LAST)]
        print(f"{code} {name}: {int(inside['year'].min())}-{int(inside['year'].max())} in window, "
              f"r with instrumental JJA {r:+.3f} over {len(m)} years")  # fmt: skip


if __name__ == "__main__":
    main()
