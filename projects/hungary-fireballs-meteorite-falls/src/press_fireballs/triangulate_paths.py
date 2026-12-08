"""Score docs/fireball_rule_triangulation.md's paths from the hand-coded station bearings in out/.

Geocodes each station once into out/fireball_stations.tsv (Nominatim, 1.1 s apart, a miss left blank for a hand
fix) and prints each event's sector overlap, track and path verdict. Usage: triangulate_paths.py OUT_DIR
"""

import csv
import itertools
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://nominatim.openstreetmap.org/search"
AGENT = "centaur-renaissance-research/1.0 (historical fireball catalogue, one-off batch)"
POINTS: dict[str, float] = {
    p: i * 22.5
    for i, p in enumerate(
        ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    )
}
HALF, MIN_SPREAD, MAX_KM2, TRAVEL_TOL, SOUND_KM = 22.5, 30.0, 2500.0, 45.0, 100.0
REACH_KM, CELL_KM = 1000.0, 5.0
KM_PER_DEG = 111.2


def _geocode(place: str) -> tuple[str, str]:
    query = {"q": f"{place}", "format": "jsonv2", "limit": 1, "countrycodes": "hu,ro,sk,rs,hr,ua,at,si"}
    request = urllib.request.Request(f"{URL}?{urllib.parse.urlencode(query)}", headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        hits = json.load(response)
    time.sleep(1.1)
    return (f"{float(hits[0]['lat']):.4f}", f"{float(hits[0]['lon']):.4f}") if hits else ("", "")


def _stations(out: Path, *, names: set[str]) -> dict[str, tuple[float, float]]:
    cache = out / "fireball_stations.tsv"
    held: dict[str, dict[str, str]] = {}
    if cache.exists():
        with cache.open(encoding="utf-8") as fh:
            held = {r["station"]: r for r in csv.DictReader(fh, delimiter="\t")}
    for n in sorted(names - held.keys()):
        lat, lon = _geocode(n.split(" (")[0].replace(" road", "").split("-")[0])
        held[n] = {"station": n, "lat": lat, "lon": lon}
        print(f"geocoded {n}: {lat},{lon}")
    with cache.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=("station", "lat", "lon"), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(held[k] for k in sorted(held))
    return {k: (float(v["lat"]), float(v["lon"])) for k, v in held.items() if v["lat"]}


def _xy(origin: tuple[float, float], *, p: tuple[float, float]) -> tuple[float, float]:
    return ((p[1] - origin[1]) * KM_PER_DEG * math.cos(math.radians(origin[0])), (p[0] - origin[0]) * KM_PER_DEG)


def _inside(st: tuple[float, float], *, bearing: float, x: float, y: float) -> bool:
    dx, dy = x - st[0], y - st[1]
    if math.hypot(dx, dy) > REACH_KM:
        return False
    az = math.degrees(math.atan2(dx, dy)) % 360
    return abs((az - bearing + 180) % 360 - 180) <= HALF


# Grid area (km2) inside every sector, its centroid, and whether it touches the reach limit (unbounded).
def _overlap(sectors: list[tuple[tuple[float, float], float]]) -> tuple[float, tuple[float, float] | None, bool]:
    cells, sx, sy, edge = 0, 0.0, 0.0, False
    span = int(REACH_KM / CELL_KM)
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            x, y = i * CELL_KM, j * CELL_KM
            if all(_inside(st, bearing=b, x=x, y=y) for st, b in sectors):
                cells += 1
                sx, sy = sx + x, sy + y
                edge |= any(math.hypot(x - st[0], y - st[1]) > REACH_KM - 2 * CELL_KM for st, _ in sectors)
    return cells * CELL_KM**2, ((sx / cells, sy / cells) if cells else None), edge


def _event(rows: list[dict[str, str]], *, where: dict[str, tuple[float, float]]) -> str:
    coded = [r for r in rows if r["vanish"] and r["station"] in where]
    origin = where[coded[0]["station"]] if coded else (47.0, 19.0)
    sound = [where[r["station"]] for r in rows if r["detonation"] == "yes" and r["station"] in where]
    # The rule asks whether any qualifying subset exists: rank passing subsets first, then size, then area.
    best, rank = None, None
    for k in range(len(coded), 1, -1):
        for sub in itertools.combinations(coded, k):
            bs = [POINTS[r["vanish"]] for r in sub]
            if max(abs((a - b + 180) % 360 - 180) for a, b in itertools.combinations(bs, 2)) < MIN_SPREAD:
                continue
            area, c, edge = _overlap([(_xy(origin, p=where[r["station"]]), POINTS[r["vanish"]]) for r in sub])
            if not area or c is None:
                continue
            far = [s for s in sound if math.dist(_xy(origin, p=s), c) > SOUND_KM]
            r = (not edge and area < MAX_KM2 and not far, not edge, k, -area)
            if rank is None or r > rank:
                best, rank = (sub, area, c, edge, far), r
    travel = [POINTS[r["travel"]] for r in rows if r["travel"]]
    agree = any(abs((a - b + 180) % 360 - 180) <= TRAVEL_TOL for a, b in itertools.combinations(travel, 2))
    mean = (
        math.degrees(
            math.atan2(sum(math.sin(math.radians(t)) for t in travel), sum(math.cos(math.radians(t)) for t in travel))
        )
        % 360
        if travel
        else None
    )
    head = f"vanish codes {len(coded)}; travel codes {len(travel)}"
    if not best:
        return f"{head}; no two sectors {MIN_SPREAD:.0f}° apart overlap; path no"
    sub, area, c, edge, far = best
    lat = origin[0] + c[1] / KM_PER_DEG
    lon = origin[1] + c[0] / (KM_PER_DEG * math.cos(math.radians(origin[0])))
    ok = not edge and area < MAX_KM2 and agree and not far
    return (
        f"{head}; stations {', '.join(r['station'] for r in sub)}; overlap {area:.0f} km2"
        f"{' (unbounded)' if edge else ''} at {lat:.2f}N {lon:.2f}E; travel "
        f"{'n/a' if mean is None else f'{mean:.0f}°'} agree {agree}; detonation misses {len(far)}; path "
        f"{'yes' if ok else 'no'}"
    )


def main() -> None:
    """Print each event's path verdict under the frozen rule."""
    out = Path(sys.argv[1])
    with (out / "fireball_triangulation_codes.tsv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    where = _stations(out, names={r["station"] for r in rows if r["vanish"] or r["detonation"] == "yes"})
    events = sorted({r["event"] for r in rows})
    paths = 0
    for e in events:
        verdict = _event([r for r in rows if r["event"] == e], where=where)
        paths += verdict.endswith("path yes")
        print(f"{e}: {verdict}")
    print(f"paths {paths} of {len(events)} events coded")


if __name__ == "__main__":
    main()
