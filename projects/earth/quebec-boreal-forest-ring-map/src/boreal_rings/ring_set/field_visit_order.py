"""The field visit's ring order for prereg.md's B2: every ring of rings-298.json at least 150 m across within 6 km
of field A's or field B's center, in one seeded random order. Run from the probe folder:
uv run python -m boreal_rings.ring_set.field_visit_order > data/field-order.csv"""

import json
import math

import numpy as np

from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon

FIELDS = {"A": (49.70, -79.22), "B": (49.87, -78.50)}
MIN_D, REACH_M, SEED = 150, 6_000, 20261125


def main() -> None:
    """Print the field rings in one seeded random order as CSV."""
    rings = json.load(open("data/rings-298.json"))
    keep = []
    for i, r in enumerate(rings):
        for name, (lat, lon) in FIELDS.items():
            if r["d"] >= MIN_D and math.hypot((r["lat"] - lat) * M_LAT, (r["lon"] - lon) * m_lon(lat)) <= REACH_M:
                keep.append((name, i, r))
    order = np.random.default_rng(SEED).permutation(len(keep))
    print("order,field,ring_index,lat,lon,diameter_m")
    for n, k in enumerate(order, 1):
        name, i, r = keep[k]
        print(f"{n},{name},{i},{r['lat']:.5f},{r['lon']:.5f},{r['d']}")


if __name__ == "__main__":
    main()
