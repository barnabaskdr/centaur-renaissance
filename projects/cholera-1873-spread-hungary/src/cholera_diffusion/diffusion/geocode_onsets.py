"""Geocode the dated settlements of `onsets_1873.tsv` through Wikidata's Hungarian labels and aliases.
Candidates outside the Kingdom of Hungary's box are dropped. A name with several candidates or none takes the QID
`data/places_hand.yaml` resolved by hand beside the county; others are written `ambiguous` or `missing`, never guessed.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.diffusion.geocode_onsets ONSETS_TSV OUT_TSV
"""

import csv
import re
import sys
from pathlib import Path

import yaml
from httpx import Client

SPARQL = "https://query.wikidata.org/sparql"
HAND = Path(__file__).resolve().parents[3] / "data/places_hand.yaml"
# 1873 spellings whose Wikidata Hungarian label is the modern one
MODERN = {
    "Losoncz": "Losonc",
    "Dömölk": "Celldömölk",
    "Vitce": "Vice",
    "Kolos": "Kolozs",
    "Gölniczbánya": "Gölnicbánya",
    "Körmöczbánya": "Körmöcbánya",
    "Szakolcza": "Szakolca",
    "Szamosujvár": "Szamosújvár",
    "Székesfejérvár": "Székesfehérvár",
    "Ujbánya": "Újbánya",
    "Ujvidék": "Újvidék",
    "Versecz": "Versec",
}
SOUTH, NORTH, WEST, EAST = 43.9, 49.7, 16.0, 26.7  # the 1873 kingdom with Transylvania, without Croatia-Slavonia
QID = re.compile(r"^Q\d{1,10}$")
POINT = re.compile(r"^Point\((-?\d{1,3}\.\d+) (-?\d{1,3}\.\d+)\)$")
# Both roots are needed: "municipality of Romania" and of Slovakia subclass the administrative
# entity (Q56061), not the human settlement (Q486972), so Reghin and Halic are invisible under it alone.
BY_NAME = """SELECT DISTINCT ?key ?item ?coord WHERE {
  VALUES ?key { %s }
  VALUES ?root { wd:Q486972 wd:Q56061 }
  { ?item rdfs:label ?key } UNION { ?item skos:altLabel ?key }
  ?item wdt:P625 ?coord ; wdt:P31/wdt:P279* ?root .
}"""
BY_QID = """SELECT DISTINCT ?key ?item ?coord WHERE {
  VALUES ?item { %s }
  ?item wdt:P625 ?coord .
  BIND(?item AS ?key)
}"""


def _ask(*, query: str, values: str) -> dict[str, set[tuple[str, float, float]]]:
    with Client(headers={"User-Agent": "research-geocode/0.1"}, timeout=120) as client:
        rows = client.get(SPARQL, params={"query": query % values, "format": "json"}).json()["results"]["bindings"]
    found: dict[str, set[tuple[str, float, float]]] = {}
    for r in rows:
        qid = r["item"]["value"].rsplit("/", 1)[-1]
        point = POINT.match(r["coord"]["value"])
        if not (QID.match(qid) and point):
            continue
        lon, lat = float(point[1]), float(point[2])
        if SOUTH <= lat <= NORTH and WEST <= lon <= EAST:
            found.setdefault(r["key"]["value"].rsplit("/", 1)[-1], set()).add((qid, lat, lon))
    return found


def _one_per_item(candidates: set[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    seen: dict[str, tuple[str, float, float]] = {}
    for qid, lat, lon in sorted(candidates):
        seen.setdefault(qid, (qid, lat, lon))
    return list(seen.values())


def main(onsets: str, out: str) -> None:
    """Geocode the onset settlements and write one row per settlement."""
    with open(onsets, newline="") as f:
        places = [r for r in csv.DictReader(f, delimiter="\t") if r["level"] == "settlement"]
    with open(HAND) as f:
        hand = {(r["place"], r["county"]): r["qid"] for r in yaml.safe_load(f)}
    names = sorted({MODERN.get(p["place"], p["place"]) for p in places})
    by_name = _ask(query=BY_NAME, values=" ".join(f'"{n}"@hu' for n in names))
    by_qid = _ask(query=BY_QID, values=" ".join(f"wd:{q}" for q in sorted(set(hand.values()))))
    counts = {"ok": 0, "hand": 0, "ambiguous": 0, "missing": 0}
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["place", "county", "query", "status", "qid", "lat", "lon"])
        for p in places:
            q = MODERN.get(p["place"], p["place"])
            chosen = hand.get((p["place"], p["county"]))
            if chosen:
                status, candidates = "hand", _one_per_item(by_qid.get(chosen, set()))
            else:
                candidates = _one_per_item(by_name.get(q, set()))
                status = "ok" if len(candidates) == 1 else ("missing" if not candidates else "ambiguous")
            counts[status] += 1
            for qid, lat, lon in candidates or [("", "", "")]:
                w.writerow([p["place"], p["county"], q, status, qid, lat, lon])
    print(counts)


if __name__ == "__main__":
    main(*sys.argv[1:])
