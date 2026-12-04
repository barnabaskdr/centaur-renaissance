"""New 2.5 km lidar views for a label round: a 2.5 km grid over Figure 4's frame, keeping cells NEAR-FAR km from the
nearest digitised dot, nearest first. Round two took 2.5-5 km (prefix n) and round three 5-7.5 km (prefix t), so no
view overlaps another round's. Usage: dot_distance_grid_views.py N OUT NEAR_KM FAR_KM PREFIX."""

import csv
import json
import math
import sys

STEP_KM = 2.5
BOX = (49.25, 50.05, -79.6, -77.45)  # lat, lat, lon, lon: Figure 4's digitised extent


def _km(a: tuple[float, float], *, b: tuple[float, float]) -> float:
    return math.hypot((a[0] - b[0]) * 111.2, (a[1] - b[1]) * 111.2 * math.cos(math.radians(a[0])))


def main() -> None:
    """Write the N nearest qualifying cells as name, lat, lon."""
    near_km, far_km, prefix = float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    dots = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open("data/priors.csv"))]
    cells, lat = [], BOX[0]
    while lat < BOX[1]:
        lon = BOX[2]
        while lon < BOX[3]:
            d = min(_km((lat, lon), b=p) for p in dots)
            if near_km <= d <= far_km:
                cells.append((d, round(lat, 5), round(lon, 5)))
            lon += STEP_KM / (111.2 * math.cos(math.radians(lat)))
        lat += STEP_KM / 111.2
    cells.sort()
    out = [
        {"view": f"{prefix}{i:03d}", "lat": la, "lon": lo, "dot_km": round(d, 2)}
        for i, (d, la, lo) in enumerate(cells[: int(sys.argv[1])])
    ]
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(f"{len(cells)} qualifying cells; wrote {len(out)}")


if __name__ == "__main__":
    main()
