"""Old air photos over the two ring fields: search NRCan's National Air Photo Library (EODMS RAPI, anonymous) for frames
over field A (u000) and field B (d037's field), and fetch the free overview JPEG of each. Full scans are paid, so this
only screens whether the rings show at all. Exploratory: probe.md, 2026-11-24.
Run from the probe folder: uv run python -m boreal_rings.sources.air_photo_search"""

import csv
import json
import re
import time
import urllib.parse
from pathlib import Path

import httpx

FIELDS = {"A": (49.702, -79.215), "B": (49.867, -78.498)}
API = "https://www.eodms-sgdot.nrcan-rncan.gc.ca/wes"
OUT = Path("data/airphoto")


def _search(lat: float, *, lon: float) -> list[dict]:
    q = urllib.parse.quote(f"CATALOG_IMAGE.THE_GEOM_4326 INTERSECTS POINT ({lon} {lat})")
    r = httpx.get(f"{API}/rapi/search?collection=NAPL&format=json&maxResults=200&query={q}", timeout=120)
    r.raise_for_status()
    return r.json()["results"]


def main() -> None:
    """Write data/airphoto/index.csv (one row per frame) and the overview JPEGs."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for field, (lat, lon) in FIELDS.items():
        for rec in _search(lat, lon=lon):
            m = dict(rec["metadata"])
            c = re.search(r"N(\d{5})W(\d{6})", rec["title"])
            row = {"field": field, "id": rec["recordId"], "date": m["Date"], "roll": m["Roll Number"],
                   "photo": m["Photo Number"], "scale": m["Scale"], "preview": m["Preview Available"],
                   "lat": int(c[1]) / 1000 if c else "", "lon": -int(c[2]) / 1000 if c else ""}  # fmt: skip
            if row["preview"] == "yes":
                p = OUT / f"{row['date'][:4]}_{row['roll']}_{row['photo']}.jpg"
                if not p.exists():
                    u = f"{API}/getObject?FeatureID=SERVICE-NAPL_0001-000000000000000000-{row['id']}&ObjectType=Overview&collectionId=NAPL&AFB=true"
                    r = httpx.get(u, timeout=120)
                    if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                        p.write_bytes(r.content)
                    time.sleep(0.5)
                row["file"] = p.name if p.exists() else ""
            rows.append(row)
    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, [*rows[0].keys(), "file"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["field"], r["date"], r["roll"], r["photo"])))
    print(json.dumps({f: sum(r["field"] == f and bool(r.get("file")) for r in rows) for f in FIELDS}))


if __name__ == "__main__":
    main()
