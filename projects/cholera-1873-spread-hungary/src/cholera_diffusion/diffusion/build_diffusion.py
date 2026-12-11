"""Join the dated onset towns to the 1872 railway network and the Duna and Tisza stems, and rank-test each distance.
Rail edges are the geometry segments of every OHM railway way open by 31 December 1872, snapped to a 4-decimal grid
(about 11 m) and then bridged across gaps under BRIDGE_KM, since `out geom` carries no node ids to share junctions.
River stems are stitched from present-day OSM ways and oriented from their northern end, the upstream one for both.
"""

import csv
import heapq
import itertools
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

from scipy.stats import spearmanr

OPEN_BY = 1872  # the network as the epidemic arrived: Munkács's onset is 10 December 1872
RAIL_KINDS = {"rail", "narrow_gauge"}
GRID = 4  # decimal places the snapping grid keeps
BRIDGE_KM = 0.3  # gap a station throat or a border crossing leaves between two ways' endpoints
ON_RAIL_KM = 8.0  # a town further than this from the network had no station in 1872
ON_RIVER_KM = 10.0  # a town further than this from a stem is not a river town
HUB = (47.5106, 19.0577)  # Pest's Nyugati terminus: Buda's Déli was a separate network until the 1877 link line
RIVERS = {"Duna": ("Duna", "Donau", "Dunav", "Dunaj", "Dunaj / Duna", "Donau / Dunaj"), "Tisza": ("Tisza",)}
STITCH_KM = 6.0  # gap OSM leaves where the stem is split, as at Esztergom, or a border section carries another name


def hav(a: tuple[float, float], *, b: tuple[float, float]) -> float:
    """Return the great-circle distance between two points in km."""
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def year(tags: dict, key: str) -> int | None:
    """Return the leading four-digit year of a tag, or None."""
    value = str(tags.get(key, ""))[:4]
    return int(value) if value.isdigit() else None


def open_rail(path: Path) -> list[dict]:
    """Return the OHM railway ways open in OPEN_BY, from the fetched Overpass JSON."""
    return [
        w
        for w in json.loads(path.read_text())["elements"]
        if w["tags"].get("railway") in RAIL_KINDS
        and (y := year(w["tags"], "start_date"))
        and y <= OPEN_BY
        and (not (e := year(w["tags"], "end_date")) or e > OPEN_BY)
    ]


def rail_graph(ways: list[dict]) -> dict[tuple[float, float], list[tuple[tuple[float, float], float]]]:
    """Build the rail graph from way geometries snapped to the grid."""
    graph: dict[tuple[float, float], list[tuple[tuple[float, float], float]]] = defaultdict(list)
    for way in ways:
        points = [(round(p["lat"], GRID), round(p["lon"], GRID)) for p in way.get("geometry", [])]
        for here, nxt in itertools.pairwise(points):
            if here == nxt:
                continue
            km = hav(here, b=nxt)
            graph[here].append((nxt, km))
            graph[nxt].append((here, km))
    bridge(graph)
    return graph


def bridge(graph: dict[tuple[float, float], list[tuple[tuple[float, float], float]]]) -> None:
    """Join graph nodes closer than BRIDGE_KM across gaps in the geometry."""
    cell = BRIDGE_KM / 111.0
    buckets: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for node in graph:
        buckets[(int(node[0] / cell), int(node[1] / cell))].append(node)
    for (row, col), nodes in list(buckets.items()):
        near = [n for dr in (-1, 0, 1) for dc in (-1, 0, 1) for n in buckets.get((row + dr, col + dc), ())]
        for node in nodes:
            for other in near:
                if other != node and (km := hav(node, b=other)) <= BRIDGE_KM:
                    graph[node].append((other, km))


def shortest(graph: dict, *, source: tuple[float, float]) -> dict[tuple[float, float], float]:
    """Return the shortest rail distance in km from the source to every reachable node."""
    best = {source: 0.0}
    queue = [(0.0, source)]
    while queue:
        dist, node = heapq.heappop(queue)
        if dist > best.get(node, math.inf):
            continue
        for nxt, km in graph[node]:
            if dist + km < best.get(nxt, math.inf):
                best[nxt] = dist + km
                heapq.heappush(queue, (dist + km, nxt))
    return best


def nearest(nodes: list[tuple[float, float]], *, point: tuple[float, float]) -> tuple[tuple[float, float], float]:
    """Return the graph node nearest the point and its distance in km."""
    best, best_km = nodes[0], math.inf
    for node in nodes:
        if abs(node[0] - point[0]) > 1.2 or abs(node[1] - point[1]) > 1.8:
            continue
        if (km := hav(node, b=point)) < best_km:
            best, best_km = node, km
    return best, best_km


def stem(ways: list[dict], *, names: tuple[str, ...]) -> list[tuple[float, float]]:
    """Stitch the named ways into chains by shared endpoints and return the longest, oriented from its northern end."""
    chains = [[(p["lat"], p["lon"]) for p in w.get("geometry", [])] for w in ways if w["tags"].get("name") in names]
    merged = True
    while merged:
        merged = False
        for i, one in enumerate(chains):
            for j, two in enumerate(chains):
                if i >= j or not one or not two:
                    continue
                if hav(one[-1], b=two[0]) < STITCH_KM:
                    chains[i], chains[j], merged = one + two[1:], [], True
                elif hav(one[-1], b=two[-1]) < STITCH_KM:
                    chains[i], chains[j], merged = one + two[-2::-1], [], True
                elif hav(one[0], b=two[-1]) < STITCH_KM:
                    chains[i], chains[j], merged = two + one[1:], [], True
                elif hav(one[0], b=two[0]) < STITCH_KM:
                    chains[i], chains[j], merged = one[::-1] + two[1:], [], True
                if merged:
                    break
            if merged:
                break
        chains = [c for c in chains if c]
    longest = max(chains, key=lambda c: sum(hav(a, b=b) for a, b in itertools.pairwise(c)))
    return longest if longest[0][0] > longest[-1][0] else longest[::-1]


def along(chain: list[tuple[float, float]], *, point: tuple[float, float]) -> tuple[float, float]:
    """Return the town's distance to the stem and the stem's arclength from its upstream end to that nearest point."""
    run, best_km, best_run = 0.0, math.inf, 0.0
    for here, nxt in itertools.pairwise(chain):
        if (km := hav(here, b=point)) < best_km:
            best_km, best_run = km, run
        run += hav(here, b=nxt)
    return best_km, best_run


def main() -> int:
    """Join the onset towns to rail and rivers, write the diffusion table and print the tests."""
    root = Path(__file__).resolve().parents[3]
    rail = open_rail(root / "dl/data/ohm_rail.json")
    rivers = json.loads((root / "dl/data/osm_rivers.json").read_text())["elements"]
    graph = rail_graph(rail)
    nodes = list(graph)
    stems = {name: stem(rivers, names=names) for name, names in RIVERS.items()}
    print(f"rail ways open by {OPEN_BY}: {len(rail)}; graph nodes: {len(nodes)}")
    for name, chain in stems.items():
        km = sum(hav(a, b=b) for a, b in itertools.pairwise(chain))
        print(f"{name} stem: {len(chain)} points, {km:.0f} km")

    places = {
        r["place"]: r
        for r in csv.DictReader((root / "out/places_1873.tsv").open(), delimiter="\t")
        if r["status"] in ("ok", "hand")  # an unresolved name has several candidate points and joins to none
    }
    onsets = list(csv.DictReader((root / "out/onsets_1873.tsv").open(), delimiter="\t"))
    hub, _ = nearest(nodes, point=HUB)
    seed_place = places["Munkács"]
    seed, seed_km = nearest(nodes, point=(float(seed_place["lat"]), float(seed_place["lon"])))
    from_hub, from_seed = shortest(graph, source=hub), shortest(graph, source=seed)
    print(f"Munkács is {seed_km:.1f} km from the 1872 network")

    rows = []
    for onset in onsets:
        place = places.get(onset["place"])
        if onset["level"] != "settlement" or not place or not place["lat"]:
            continue
        point = (float(place["lat"]), float(place["lon"]))
        node, node_km = nearest(nodes, point=point)
        on_rail = node_km <= ON_RAIL_KM
        duna_km, duna_run = along(stems["Duna"], point=point)
        tisza_km, tisza_run = along(stems["Tisza"], point=point)
        river, river_km, river_run = (
            ("Duna", duna_km, duna_run) if duna_km <= tisza_km else ("Tisza", tisza_km, tisza_run)
        )
        rows.append(
            {
                "place": onset["place"],
                "county": onset["county"],
                "lat": point[0],
                "lon": point[1],
                "onset_date": onset["onset_date"],
                "grade": onset["grade"],
                "day": (date.fromisoformat(onset["onset_date"]) - date(1872, 12, 1)).days,
                "rail_km_to_node": round(node_km, 1),
                "on_rail_1872": int(on_rail),
                "rail_km_hub": round(from_hub[node], 1) if on_rail and node in from_hub else "",
                "rail_km_seed": round(from_seed[node], 1) if on_rail and node in from_seed else "",
                "gc_km_hub": round(hav(point, b=HUB), 1),
                "gc_km_seed": round(hav(point, b=(float(seed_place["lat"]), float(seed_place["lon"]))), 1),
                "river": river if river_km <= ON_RIVER_KM else "",
                "river_km": round(river_km, 1),
                "river_run_km": round(river_run, 1),
            }
        )
    prior(rows, graph=graph, nodes=nodes)
    out = root / "out/diffusion_1873.tsv"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    report(rows)
    print(f"wrote {out.relative_to(root)}: {len(rows)} towns")
    return 0


def prior(rows: list[dict], *, graph: dict, nodes: list[tuple[float, float]]) -> None:
    """Add each town's distance to the nearest town with an earlier onset, by rail where both are on the network."""
    sources = {}
    for row in rows:
        if row["on_rail_1872"]:
            sources[row["place"]] = shortest(graph, source=nearest(nodes, point=(row["lat"], row["lon"]))[0])
    for row in rows:
        here = (row["lat"], row["lon"])
        earlier = [r for r in rows if r["day"] < row["day"]]
        row["gc_km_prior"] = round(min(hav(here, b=(r["lat"], r["lon"])) for r in earlier), 1) if earlier else ""
        row["lag_days"] = min(row["day"] - r["day"] for r in earlier) if earlier else ""
        by_rail = []
        if row["on_rail_1872"]:
            node = nearest(nodes, point=here)[0]
            for other in earlier:
                if other["on_rail_1872"] and (km := sources[other["place"]].get(node)) is not None:
                    by_rail.append((km, row["day"] - other["day"]))
        row["rail_km_prior"] = round(min(by_rail)[0], 1) if by_rail else ""
        row["rail_lag_days"] = min(by_rail)[1] if by_rail else ""


def report(rows: list[dict]) -> None:
    """Print the rank tests of onset day against each distance."""
    on_rail = [r for r in rows if r["on_rail_1872"]]
    print(f"\ntowns dated and geocoded: {len(rows)}; on the 1872 network: {len(on_rail)}")
    for label, subset, key in (
        ("rail km from Pest", [r for r in on_rail if r["rail_km_hub"] != ""], "rail_km_hub"),
        ("rail km from Munkács", [r for r in on_rail if r["rail_km_seed"] != ""], "rail_km_seed"),
        ("straight km from Pest", rows, "gc_km_hub"),
        ("straight km from Munkács", rows, "gc_km_seed"),
        ("straight km from Munkács, 1873 onsets", [r for r in rows if r["onset_date"] >= "1873"], "gc_km_seed"),
        ("on-network towns, straight km from Pest", on_rail, "gc_km_hub"),
    ):
        if len(subset) > 4:
            rho, p = spearmanr([r[key] for r in subset], [r["day"] for r in subset])
            print(f"  onset day vs {label}: rho={rho:+.3f} p={p:.3f} n={len(subset)}")
    for label, subset, key, target in (
        (
            "rail km to the nearest earlier town",
            [r for r in on_rail if r["rail_km_prior"] != ""],
            "rail_km_prior",
            "rail_lag_days",
        ),
        (
            "straight km to the nearest earlier town",
            [r for r in rows if r["gc_km_prior"] != ""],
            "gc_km_prior",
            "lag_days",
        ),
    ):
        if len(subset) > 4:
            rho, p = spearmanr([r[key] for r in subset], [r[target] for r in subset])
            print(f"  lag behind that town vs {label}: rho={rho:+.3f} p={p:.3f} n={len(subset)}")
    for river in ("Duna", "Tisza"):
        subset = [r for r in rows if r["river"] == river]
        if len(subset) > 4:
            rho, p = spearmanr([r["river_run_km"] for r in subset], [r["day"] for r in subset])
            print(f"  onset day vs downstream km along the {river}: rho={rho:+.3f} p={p:.3f} n={len(subset)}")
    print(f"  river towns: {sum(1 for r in rows if r['river'])} within {ON_RIVER_KM:.0f} km of a stem")


if __name__ == "__main__":
    raise SystemExit(main())
