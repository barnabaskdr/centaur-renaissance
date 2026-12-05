"""Lay out the 2.5 km views tiling a 5 x 5 block around one rated view, its centre left out, for the satellite page,
so a single marked ring can meet the candidate rule (two rings in one view or adjacent views).
Usage: ring_neighbour_block_views.py VIEWS_JSON VIEW PREFIX SEED OUT_JSON (views PREFIX000…, shuffled)"""

import json
import math
import random
import sys

STEP_M = 2500  # one view's width, so the block tiles without gaps or overlap


def main(views: str, name: str, prefix: str, seed: int, out: str) -> None:
    """Write the 24 neighbour views of NAME to OUT, shuffled with SEED."""
    c = next(v for v in json.load(open(views)) if v["view"] == name)
    dlat = STEP_M / 111_320
    dlon = dlat / math.cos(math.radians(c["lat"]))
    cells = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if (i, j) != (0, 0)]
    random.Random(seed).shuffle(cells)
    rows = [
        {"view": f"{prefix}{k:03d}", "lat": round(c["lat"] + i * dlat, 5), "lon": round(c["lon"] + j * dlon, 5)}
        for k, (i, j) in enumerate(cells)
    ]
    json.dump(rows, open(out, "w"), indent=1)
    print(f"✅ {len(rows)} views around {name} → {out}")


if __name__ == "__main__":
    main(views=sys.argv[1], name=sys.argv[2], prefix=sys.argv[3], seed=int(sys.argv[4]), out=sys.argv[5])
