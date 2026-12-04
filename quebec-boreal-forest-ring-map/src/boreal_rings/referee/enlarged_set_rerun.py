"""Rerun annular_trough_profiles.py, ecoforest_stands.py and soil_till_geochemistry.py unchanged on the 298 rings plus
the 2026-11-29 marks (probe.md's freeze of 2026-11-29). The scripts run in a folder whose data/ links every real data
entry except rings-298.json, which holds the enlarged set, and their outputs, so the 298-ring results stay untouched."""

import csv
import json
import math
import os
import subprocess
import sys

MARKS = ["data/airphoto/marks-small-2026-11-29.csv", "data/airphoto/marks-hunt-2026-11-29.csv"]
OUTS = {"rings-298.json", "trough.csv", "ecoforest.csv", "geochem.csv"}
RUN = os.path.abspath("results/rerun-enlarged")
# Each test by its command-line word, which also names its log.
TESTS = {
    "geochem": "boreal_rings.cause_tests.soil_till_geochemistry",
    "ecoforest": "boreal_rings.cause_tests.ecoforest_stands",
    "trough": "boreal_rings.cause_tests.annular_trough_profiles",
}
M_LAT = 111_200.0


def _dist(a: dict, *, b: dict) -> float:
    return math.hypot((a["lat"] - b["lat"]) * M_LAT, (a["lon"] - b["lon"]) * M_LAT * math.cos(math.radians(a["lat"])))


def enlarged(drop_layer: str) -> list[dict]:
    """Return the listed rings plus every mark outside each listed ring and each earlier mark (the larger radius)."""
    rs = json.load(open("data/rings-298.json"))
    kept: list[dict] = []
    for path in MARKS:
        for m in csv.DictReader(open(path)):
            c = {"lat": float(m["lat"]), "lon": float(m["lon"]), "d": float(m["diameter_m"]), "view": m["tile"]}
            if m["layer"] == drop_layer or any(_dist(c, b=r) < r["d"] / 2 for r in rs):
                continue
            if all(_dist(c, b=k) >= max(c["d"], k["d"]) / 2 for k in kept):
                kept.append(c)
    print(f"📍 {len(rs)} listed + {len(kept)} marks (layer dropped: {drop_layer or 'none'})")
    return rs + kept


def main() -> None:
    """Build the run folder for the chosen variant and run the three frozen tests in it."""
    drop = sys.argv[1] if len(sys.argv) > 1 else ""
    run = f"{RUN}{'-no-' + drop if drop else ''}"
    os.makedirs(f"{run}/data", exist_ok=True)
    for name in os.listdir("data"):
        link = f"{run}/data/{name}"
        if name not in OUTS and not os.path.lexists(link):
            os.symlink(os.path.realpath(f"data/{name}"), link)
    json.dump(enlarged(drop_layer=drop), open(f"{run}/data/rings-298.json", "w"))
    for test in sys.argv[2:] or list(TESTS):
        with open(f"{run}/{test}.log", "w") as log:
            subprocess.run([sys.executable, "-m", TESTS[test]], cwd=run, stdout=log, stderr=subprocess.STDOUT,
                           check=True)  # fmt: skip
        print(f"✅ {test}: {run}/{test}.log")


if __name__ == "__main__":
    main()
