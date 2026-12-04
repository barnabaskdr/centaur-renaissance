"""Turn the lidar confirm page's CSV into deduplicated ring labels: neighbouring views overlap, so a ring is kept once
when centres fall within half the smaller diameter (40 m floor), the largest call winning. Usage: confirm_page_labels.py
CSV."""

import csv
import json
import math
import sys
from collections import Counter

rows = list(csv.DictReader(open(sys.argv[1])))
rings = sorted((r for r in rows if r["verdict"] == "ring"), key=lambda r: -int(r["diameter_m"]))
labels: list[dict] = []
for r in rings:
    lon, lat, d = float(r["lon"]), float(r["lat"]), int(r["diameter_m"])
    m = 111_200 * math.cos(math.radians(lat))
    if any(
        math.hypot((lon - k["lon"]) * m, (lat - k["lat"]) * 111_200) < max(40, min(d, k["diameter_m"]) / 2)
        for k in labels
    ):
        continue
    labels.append({"dot": r["dot"], "lon": lon, "lat": lat, "diameter_m": d, "source": r["source"]})
json.dump(labels, open("data/ring-labels.json", "w"), indent=1)
per_dot = Counter(r["verdict"] for r in {r["dot"]: r for r in rows}.values())
print(f"✅ {len(rings)} ring rows → {len(labels)} unique rings; views by verdict {dict(per_dot)}")
