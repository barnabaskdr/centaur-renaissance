"""List each individual near_baseline_flags.py flags in the European set, with its site, age, δ15N, baseline size
and excess. Reuses that module's frozen herbivores, excess and flag line unchanged; it only reports.
Arguments: HAND_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nitrogen_offset_flags.linked_individuals import SAME_BP, SAME_KM, cima, isoarch
from nitrogen_offset_flags.near_baseline_flags import FLAG_PERMIL, RADIUS_KM, excess, herbivores, organic


def main() -> None:
    """Print each flagged European individual with its site, age, δ15N, baseline size and excess."""
    hand = Path(sys.argv[1])
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    herb, n15 = herbivores(hand=hand, x=x), organic(x=x)
    b = cima(hand=hand)
    b = pd.DataFrame({"source": "CIMA", "site": b["Site_Name"], "country": b["Modern_Country"],
                      "lat": b["lat"], "lon": b["lon"], "bp": b["bp"], "n15": b["n15"]})  # fmt: skip
    i = isoarch(hand=hand)
    i = pd.DataFrame({"source": "IsoArcH", "site": i["Location name"], "country": i.get("Country", ""),
                      "lat": i["Latitude"], "lon": i["Longitude"], "bp": i["bp"],
                      "n15": i["Material identifier"].map(n15)}).dropna(subset=["lat", "lon", "bp", "n15"])  # fmt: skip
    dup = [
        bool(((np.hypot(b["lat"] - la, (b["lon"] - lo) * np.cos(np.radians(la))) * 111 < SAME_KM)
              & ((b["bp"] - bp).abs() <= SAME_BP)).any())
        for la, lo, bp in zip(i["lat"], i["lon"], i["bp"], strict=True)
    ]  # fmt: skip
    t = pd.concat([b, i[~np.array(dup, bool)]], ignore_index=True)
    t["excess"] = excess(h=t, herb=herb)
    t["n_herb"] = [
        int((np.hypot(herb["lat"] - la, (herb["lon"] - lo) * np.cos(np.radians(la))) * 111 <= RADIUS_KM).sum())
        for la, lo in zip(t["lat"], t["lon"], strict=True)
    ]
    f = t[t["excess"] >= FLAG_PERMIL].sort_values("excess", ascending=False)
    print(f"{len(t)} individuals, {int(t['excess'].notna().sum())} with a baseline, {len(f)} flagged")
    print(f[["source", "site", "country", "bp", "n15", "n_herb", "excess"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
