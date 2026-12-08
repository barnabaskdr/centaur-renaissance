"""Count what NEENA (Baltic to Central Asia) adds before any rule is frozen on it: target humans without a 10 km
baseline that gain one from its herbivores, its own dated European humans after 500 CE with δ15N that would hold a
baseline, and herbivores near the Danish monasteries. Reads coordinates, dates and whether δ15N is present, never a
δ15N value. Arguments: HAND_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nitrogen_offset_flags.herbivore_table_coverage import table, within
from nitrogen_offset_flags.linked_individuals import AFTER_CE, EUROPE, SAME_BP, SAME_KM, cima, isoarch, num
from nitrogen_offset_flags.monastery_coverage import SITES
from nitrogen_offset_flags.near_baseline_flags import MIN_HERB, RADIUS_KM, herbivores, organic


def same_person(a: pd.DataFrame, *, b: pd.DataFrame) -> np.ndarray:
    """Whether each row of A is already in B: within SAME_KM and SAME_BP."""
    return np.array([
        bool(((np.hypot(b["lat"] - la, (b["lon"] - lo) * np.cos(np.radians(la))) * 111 < SAME_KM)
              & ((b["bp"] - bp).abs() <= SAME_BP)).any())
        for la, lo, bp in zip(a["lat"], a["lon"], a["bp"], strict=True)
    ], bool)  # fmt: skip


def main() -> None:
    """Print NEENA's added coverage for the frozen 10 km rule."""
    hand = Path(sys.argv[1])
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    herb, n15 = herbivores(hand=hand, x=x), organic(x=x)
    b, i = cima(hand=hand), isoarch(hand=hand)
    i = pd.DataFrame({"lat": i["Latitude"], "lon": i["Longitude"], "bp": i["bp"],
                      "n15": i["Material identifier"].map(n15)}).dropna()  # fmt: skip
    t = pd.concat([b[["lat", "lon", "bp"]], i[~same_person(i, b=b)][["lat", "lon", "bp"]]], ignore_index=True)
    a = pd.read_csv(hand / "neena" / "neena_animals-v1.csv", low_memory=False)
    nh = table(a["Trophic_Category"], lat=a["Latitude"], lon=a["Longitude"], n15=a["d15N_Collagen"])
    old, add = within(t, pts=herb), within(t, pts=nh)
    bare = old < MIN_HERB
    print(f"NEENA herbivores with δ15N {len(nh)}; in the Europe box {int(nh['lat'].between(*EUROPE['lat']).sum())}")
    print(f"target {len(t)}, {int(bare.sum())} without a {RADIUS_KM} km baseline; NEENA gives one to "
          f"{int((bare & (old + add >= MIN_HERB)).sum())}")  # fmt: skip
    h = pd.read_excel(hand / "neena" / "neena_humans-v1.xlsx")
    h = pd.DataFrame({"lat": num(h["Latitude"]), "lon": num(h["Longitude"]), "bp": num(h["14C"]),
                      "has_n15": num(h["δ15N Collagen"]).notna(), "after": num(h["Min. Year (95%)"]) >= AFTER_CE,
                      "country": h["Modern Country"]})  # fmt: skip
    eu = h["lat"].between(*EUROPE["lat"]) & h["lon"].between(*EUROPE["lon"])
    new = h[eu & h["after"] & h["bp"].notna() & h["has_n15"]].dropna(subset=["lat", "lon"])
    new = new[~same_person(new, b=t)]
    base = within(new, pts=pd.concat([herb, nh])) >= MIN_HERB
    print(f"NEENA humans {len(h)}; European after {AFTER_CE} CE with a radiocarbon age and δ15N, not already in the "
          f"target, {len(new)}; with a {RADIUS_KM} km baseline {int(base.sum())}")  # fmt: skip
    print(f"  by country, with a baseline: {new[base]['country'].value_counts().to_dict()}")
    for site, burials, lat, lon in SITES:
        km = np.hypot(nh["lat"] - lat, (nh["lon"] - lon) * np.cos(np.radians(lat))) * 111
        print(f"{site}: {burials} burials; NEENA herbivores within {RADIUS_KM}/30 km {(km <= RADIUS_KM).sum()}/"
              f"{(km <= 30).sum()}")  # fmt: skip


if __name__ == "__main__":
    main()
