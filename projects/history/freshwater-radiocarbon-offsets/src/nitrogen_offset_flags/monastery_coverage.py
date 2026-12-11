"""Count the herbivores near each Danish monastery in Rasmussen et al. 2026 (27 burials, six dated before their
monastery's foundation), to see whether the frozen 10 km rule could use them as a medieval control. Reads coordinates
and whether δ15N is present, never a value. Arguments: HAND_DIR"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nitrogen_offset_flags.herbivore_table_coverage import table
from nitrogen_offset_flags.near_baseline_flags import MIN_HERB, RADIUS_KM, herbivores

# Site, burials, latitude, longitude: Rasmussen et al. 2026 Table 1; town or abbey centre from OpenStreetMap Nominatim
SITES = [("Svendborg Franciscan", 11, 55.0637, 10.6085), ("Øm Cistercian", 6, 56.0521, 9.7492),
         ("Viborg Mariakloster", 3, 56.4469, 9.4059), ("Horsens Franciscan", 2, 55.8612, 9.8445),
         ("Schleswig Dominican", 2, 54.5185, 9.5653), ("Aalborg Franciscan", 2, 57.0463, 9.9215),
         ("Svendborg Sct Jørgens", 1, 55.0637, 10.6085)]  # fmt: skip


def main() -> None:
    """Print, per site, the herbivores within 10 and 30 km in the frozen tables and in the newer ones."""
    hand = Path(sys.argv[1])
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    frozen = herbivores(hand=hand, x=x)
    c = pd.read_excel(hand / "cima-animals-30.06.2025.xlsx")
    m = pd.read_csv(hand / "maia_animal.csv", sep=";", low_memory=False, encoding="utf-8-sig")
    j = pd.read_excel(hand / "isotopia-animals-2024.xlsx")
    newer = pd.concat([
        table(c["Trophic Category"], lat=c["Latitude"], lon=c["Longitude"], n15=c["δ15N Collagen"]),
        table(m["Trophic_Category"], lat=m["Latitude_N"], lon=m["Longitude_E"], n15=m["d15N_Collagen"]),
        table(j["Trophic_Category"], lat=j["Latitude"], lon=j["Longitude"], n15=j["δ15N_Collagen"]),
    ])  # fmt: skip
    print(
        f"site: burials; herbivores within {RADIUS_KM}/30 km, frozen tables | newer tables (baseline needs {MIN_HERB})"
    )
    for site, burials, lat, lon in SITES:
        n = []
        for pts in (frozen, newer):
            km = np.hypot(pts["lat"] - lat, (pts["lon"] - lon) * np.cos(np.radians(lat))) * 111
            n += [int((km <= RADIUS_KM).sum()), int((km <= 30).sum())]
        print(f"{site}: {burials}; {n[0]}/{n[1]} | {n[2]}/{n[3]}")


if __name__ == "__main__":
    main()
