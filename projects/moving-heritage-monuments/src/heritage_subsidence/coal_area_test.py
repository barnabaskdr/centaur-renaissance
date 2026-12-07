"""Test whether England's flagged listed buildings lie in Coal Authority coal-mining areas more than unflagged ones.
Flagged: relative velocity below FLAG_MM (the England ranking's line); controls: a seeded draw of DRAW per flagged
entry. Rule frozen in probe.md 2026-11-25 before any point is queried.
Arguments: RESULTS_DIR"""

import csv
import json
import random
import sys
import time
from math import comb
from pathlib import Path

from httpx import Client

FLAG_MM, DRAW, SEED, ALPHA = -6.30, 10, 2026, 0.05
CAUK = "https://services-eu1.arcgis.com/Qn4lKcPDVHNivEyr/arcgis/rest/services/{}/FeatureServer/0/query"
LAYERS = ("DevelopmentHighRiskArea", "DevelopmentLowRiskArea")


def inside(client: Client, layer: str, lat: float, lon: float) -> bool:
    """Return whether the point falls in any polygon of the layer."""
    params = {
        "geometry": json.dumps({"x": lon, "y": lat}),
        "geometryType": "esriGeometryPoint",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "returnCountOnly": "true",
        "f": "json",
    }
    r = client.get(CAUK.format(layer), params=params, timeout=60)
    r.raise_for_status()
    count = r.json()["count"]
    if not isinstance(count, int):
        raise ValueError(f"{layer}: non-integer count")
    return count > 0


def fisher_greater(a: int, *, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p that the first row's share of 'in' exceeds the second's; rows (in, out)."""
    n1, n2, k = a + b, c + d, a + c
    total = comb(n1 + n2, k)
    return sum(comb(n1, i) * comb(n2, k - i) for i in range(a, min(n1, k) + 1)) / total


def main() -> None:
    """Print the flagged and control shares inside the coal-mining areas and the Fisher test verdict."""
    out = Path(sys.argv[1])
    rows = [r for r in csv.DictReader((out / "england_monuments_relative.csv").open()) if r["rel"]]
    flagged = [r for r in rows if float(r["rel"]) < FLAG_MM]
    rest = [r for r in rows if float(r["rel"]) >= FLAG_MM]
    control = random.Random(SEED).sample(rest, k=DRAW * len(flagged))
    cache_path = out / "out" / "mining_check_points.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    with Client() as client:
        for r in flagged + control:
            for layer in LAYERS:
                key = f"{r['id']}|{layer}"
                if key not in cache:
                    cache[key] = inside(client=client, layer=layer, lat=float(r["lat"]), lon=float(r["lon"]))
                    time.sleep(0.2)
            cache_path.write_text(json.dumps(cache))
    print(f"flagged {len(flagged)}, controls {len(control)} (seed {SEED})")
    for name, layers in (("high risk", LAYERS[:1]), ("reporting area (high or low)", LAYERS)):
        f_in = sum(any(cache[f"{r['id']}|{x}"] for x in layers) for r in flagged)
        c_in = sum(any(cache[f"{r['id']}|{x}"] for x in layers) for r in control)
        p = fisher_greater(a=f_in, b=len(flagged) - f_in, c=c_in, d=len(control) - c_in)
        print(f"{name}: flagged {f_in}/{len(flagged)}, controls {c_in}/{len(control)}, one-sided Fisher p {p:.4f}")
        if name.startswith("reporting"):
            print("MINING-LINKED" if p < ALPHA else "NOT LINKED")


if __name__ == "__main__":
    main()
