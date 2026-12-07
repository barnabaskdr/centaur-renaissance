"""Historic England's listed-building points (NHLE, OGL) from its ArcGIS layer, as one CSV of id, grade, lat, lon.
Run from the probe folder; no arguments."""

import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

LAYER = (
    "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/"
    "National_Heritage_List_for_England_NHLE_v02_VIEW/FeatureServer/0/query"
)
OUT = Path("dl/nhle/points.csv")


def page(after: int) -> list[dict]:
    """Return the next 2,000 NHLE features after an OBJECTID."""
    q = {"where": f"OBJECTID>{after}", "outFields": "OBJECTID,ListEntry,Grade", "outSR": "4326",
         "orderByFields": "OBJECTID", "resultRecordCount": "2000", "f": "json"}  # fmt: skip
    with urllib.request.urlopen(f"{LAYER}?{urllib.parse.urlencode(q)}", timeout=120) as r:
        return json.load(r)["features"]


def main() -> None:
    """Write every NHLE listed-building point to the CSV."""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    after, n = 0, 0
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "grade", "lat", "lon"])
        while feats := page(after):
            for ft in feats:
                a, pts = ft["attributes"], (ft.get("geometry") or {}).get("points") or []
                if pts:
                    w.writerow([a["ListEntry"], a["Grade"], round(pts[0][1], 6), round(pts[0][0], 6)])
                    n += 1
            after = feats[-1]["attributes"]["OBJECTID"]
    print(f"{n} points -> {OUT}")


if __name__ == "__main__":
    main()
