"""Count how many European after-500-CE humans without a near_baseline_flags.py baseline would gain one from a new
herbivore table (MAIA's and Isotòpia's animals added; CIMA's 30.06.2025 animals replacing its 2021 ones), reading
only coordinates and whether δ15N is present, never a value.
Arguments: HAND_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nitrogen_offset_flags.linked_individuals import SAME_BP, SAME_KM, cima, isoarch, num
from nitrogen_offset_flags.near_baseline_flags import MIN_HERB, RADIUS_KM, herbivores, organic


def within(h: pd.DataFrame, *, pts: pd.DataFrame) -> np.ndarray:
    """Number of points within RADIUS_KM of each human."""
    return np.array([
        int((np.hypot(pts["lat"] - la, (pts["lon"] - lo) * np.cos(np.radians(la))) * 111 <= RADIUS_KM).sum())
        for la, lo in zip(h["lat"], h["lon"], strict=True)
    ])  # fmt: skip


def table(trophic: pd.Series, *, lat: pd.Series, lon: pd.Series, n15: pd.Series) -> pd.DataFrame:
    """Coordinates of the herbivores that carry a collagen δ15N value."""
    keep = trophic.astype(str).str.lower().str.startswith("herbiv") & num(n15).notna()
    return pd.DataFrame({"lat": num(lat[keep]), "lon": num(lon[keep])}).dropna()


def main() -> None:
    """Print how many baseline-less humans each new herbivore table would give a 10 km baseline."""
    hand = Path(sys.argv[1])
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    herb, n15 = herbivores(hand=hand, x=x), organic(x=x)
    b, i = cima(hand=hand), isoarch(hand=hand)
    i = pd.DataFrame({"lat": i["Latitude"], "lon": i["Longitude"], "bp": i["bp"],
                      "n15": i["Material identifier"].map(n15)}).dropna()  # fmt: skip
    dup = [
        bool(((np.hypot(b["lat"] - la, (b["lon"] - lo) * np.cos(np.radians(la))) * 111 < SAME_KM)
              & ((b["bp"] - bp).abs() <= SAME_BP)).any())
        for la, lo, bp in zip(i["lat"], i["lon"], i["bp"], strict=True)
    ]  # fmt: skip
    t = pd.concat([b[["lat", "lon"]], i[~np.array(dup, bool)][["lat", "lon"]]], ignore_index=True)
    old = within(t, pts=herb)
    bare = old < MIN_HERB
    print(f"target {len(t)}, {int(bare.sum())} without a {RADIUS_KM} km baseline")
    m = pd.read_csv(hand / "maia_animal.csv", sep=";", low_memory=False, encoding="utf-8-sig")
    c = pd.read_excel(hand / "cima-animals-30.06.2025.xlsx")
    a = pd.read_csv(hand / "cima-animals-29.05.2021-csv.csv", sep=";", low_memory=False, encoding="latin-1")
    a = a[a["Entry_ID"].notna()]
    c21 = table(a["Trophic_Category"], lat=a["Latitude"], lon=a["Longitude"], n15=a["d15N_Collagen"])
    c25 = table(c["Trophic Category"], lat=c["Latitude"], lon=c["Longitude"], n15=c["δ15N Collagen"])
    maia = within(
        t, pts=table(m["Trophic_Category"], lat=m["Latitude_N"], lon=m["Longitude_E"], n15=m["d15N_Collagen"])
    )
    j = pd.read_excel(hand / "isotopia-animals-2024.xlsx")
    iso = within(t, pts=table(j["Trophic_Category"], lat=j["Latitude"], lon=j["Longitude"], n15=j["δ15N_Collagen"]))
    swap = old - within(t, pts=c21) + within(t, pts=c25)
    runs = {"MAIA animals added": old + maia, "Isotòpia animals added": old + iso, "CIMA 2025 animals for 2021": swap,
            "all three": swap + maia + iso}  # fmt: skip
    for name, n in runs.items():
        print(f"{name}: {int((bare & (n >= MIN_HERB)).sum())} gain a baseline")


if __name__ == "__main__":
    main()
