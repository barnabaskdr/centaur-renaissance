"""Merge ring-labels.json with every ring row of the later rating CSVs, deduplicated at 40 m: the 298 rings of the
ring-field page (data/rings-298.json). Run from the probe folder as -m boreal_rings.ring_set.ring_set_merge."""

import csv
import json
import math

LABELS = "results/labels/"
CSVS = ["ring-confirm-patch2.csv", "ring-confirm-field.csv", "ring-confirm-r5.csv", "ring-confirm-all.csv"]


def main() -> None:
    """Write data/rings-298.json."""
    rings = [
        {"lat": r["lat"], "lon": r["lon"], "d": r["diameter_m"], "view": r["dot"]}
        for r in json.load(open(LABELS + "ring-labels.json"))
    ]
    for name in CSVS:
        for r in csv.DictReader(open(LABELS + name)):
            if r["verdict"] != "ring" or not r["lat"]:
                continue
            la, lo = float(r["lat"]), float(r["lon"])
            if any(math.hypot((x["lat"] - la) * 111200, (x["lon"] - lo) * 71700) < 40 for x in rings):
                continue
            rings.append({"lat": la, "lon": lo, "d": int(float(r["diameter_m"] or 150)), "view": r["dot"]})
    for x in rings:
        x["lat"], x["lon"] = round(x["lat"], 5), round(x["lon"], 5)
    json.dump(rings, open("data/rings-298.json", "w"))
    print(len(rings))


if __name__ == "__main__":
    main()
