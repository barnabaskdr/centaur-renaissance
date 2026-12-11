"""Do the 2026-11-29 sweep rings share the belt's dome? Each Quebec sweep ring's dome (interior median within 0.5 R
minus the 1.4–1.8 R median) on HRDEM, against the 298 rings' in trough.csv. Rule and line: probe.md's follow-ups
frozen 2026-11-30. Run from the probe folder: uv run python -m boreal_rings.sweeps.sweep_site_domes"""

import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from httpx import Client
from rasterio.coords import BoundingBox

from boreal_rings.cause_tests import annular_trough_profiles as trough

MARKS = "data/airphoto/marks-sweep-2026-11-29.csv"
SHORTLIST = "results/sweep-lidar/shortlist.json"
STAC = "https://datacube.services.geo.ca/pgstac/api/search"
ITEMS = "data/hrdem-sweep-stac.json"  # HRDEM items found per sweep ring, cached
ANTICOSTI = "s000"


def _urls(rings: list[dict]) -> list[tuple[str, BoundingBox]]:
    if not os.path.exists(ITEMS):
        found: dict[str, dict] = {}
        with Client(timeout=60) as client:
            for r in rings:
                bbox = f"{r['lon'] - 0.02},{r['lat'] - 0.02},{r['lon'] + 0.02},{r['lat'] + 0.02}"
                reply = client.get(STAC, params={"collections": "hrdem-lidar", "bbox": bbox, "limit": 20})
                reply.raise_for_status()
                found |= {f["id"]: f for f in reply.json()["features"]}
        json.dump({"features": list(found.values())}, open(ITEMS, "w"))
    fs = sorted(json.load(open(ITEMS))["features"], key=lambda f: f["id"], reverse=True)  # newest survey first
    out = []
    for f in fs:
        with rasterio.open("/vsicurl/" + f["assets"]["dtm"]["href"]) as ds:
            if ds.crs.to_epsg() != 3979:
                raise SystemExit(f"{f['id']}: not EPSG:3979")
            out.append((f["assets"]["dtm"]["href"], ds.bounds))
    return out


def main() -> None:
    """Print each sweep site's ring domes against the belt rings' 5th–95th percentile range and the frozen line."""
    sites = json.load(open(SHORTLIST))
    marks = [m for m in csv.DictReader(open(MARKS)) if m["verdict"] == "ring"]
    if any(int(m["tile"][1:]) >= len(sites) for m in marks):
        raise SystemExit("a mark names a site outside the shortlist")
    rings = [
        {"site": m["tile"], "lat": float(m["lat"]), "lon": float(m["lon"]), "d": float(m["diameter_m"])} for m in marks
    ]
    urls = _urls(rings)
    with ThreadPoolExecutor(8) as ex:
        profs = list(ex.map(lambda r: trough._profile(r, urls=urls), rings))
    belt = np.array(
        [float(r["b0.00"]) - float(r["b1.95"]) for r in csv.DictReader(open(trough.OUT)) if r["kind"] == "ring"]
    )
    lo, hi = np.nanpercentile(belt, [5, 95])
    n, med = np.isfinite(belt).sum(), np.nanmedian(belt)
    print(f"belt rings {n}: median dome {med * 100:+.0f} cm, 5–95% {lo * 100:+.0f} to {hi * 100:+.0f} cm")
    for site in sorted({r["site"] for r in rings}):
        dome = np.array(
            [p[0] - p[-1] for r, p in zip(rings, profs, strict=True) if r["site"] == site and p is not None]
        )
        n = sum(r["site"] == site for r in rings)
        if not len(dome):
            print(f"{site}: 0 of {n} rings profiled")
            continue
        med = float(np.median(dome))
        print(
            f"{site}: {len(dome)} of {n} rings, median dome {med * 100:+.0f} cm, each "
            + " ".join(f"{x * 100:+.0f}" for x in sorted(dome))
        )
        if site == ANTICOSTI:
            verdict = (
                "the belt's form"
                if 0 < med and lo <= med <= hi
                else "depressions"
                if med < 0 and med < lo
                else "unresolved"
            )
            print(f"Anticosti line: {verdict}")


if __name__ == "__main__":
    main()
