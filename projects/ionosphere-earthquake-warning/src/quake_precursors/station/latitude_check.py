"""Exploratory, after the frozen spatial call: Spearman rho of spatial_test.py's Noto peak depletion against station
latitude, and of latitude against distance, over the same stations.
Arguments: none   (from the probe folder)"""

import numpy as np

from quake_precursors.station.spatial_test import DUPLICATE, EPICENTRE, _km, _spearman

# Noto window peak depletions below the limit, TECU, as k_spatial.log prints them.
PEAK = {"MSSA": 6.36, "USUD": 8.57, "CHOF": 8.66, "TSK2": 7.17, "TSKB": 8.62, "ISHI": 8.38, "MIZU": 7.49,
        "STK2": 7.70, "AIRA": 10.02, "GMSD": 9.46, "CCJ2": 15.11}  # fmt: skip


def main() -> None:
    """Print rho of depletion against latitude and latitude against distance, with and without the duplicate."""
    pos = {s: np.load(f"out/spatial/{s.lower()}.npz")["pos"] for s in PEAK}
    for name, kept in (("without duplicate", [s for s in PEAK if s not in DUPLICATE]), ("all", list(PEAK))):
        lat = np.array([pos[s][0] for s in kept])
        km = np.array([_km(EPICENTRE, b=tuple(pos[s])) for s in kept])
        depth = np.array([PEAK[s] for s in kept])
        print(
            f"{name}, {len(kept)} stations: depletion~latitude rho {_spearman(depth, y=lat):+.3f}, "
            f"depletion~distance {_spearman(depth, y=km):+.3f}, latitude~distance {_spearman(lat, y=km):+.3f}"
        )


if __name__ == "__main__":
    main()
