"""Every Wikidata item with a heritage designation (P1435) and a coordinate (P625) in an EGMS country, from QLever's
Wikidata endpoint, as dl/wikidata/points.csv: qid, country (ISO 3166-1 alpha-2), lat, lon, label, designations.
Hungary, the Netherlands and England (items with an NHLE id) are left out: their national registers ran already."""

import csv
import io
import re
import time
from pathlib import Path

from requests import post

from heritage_subsidence.europe.tiles_served import COUNTRIES

ENDPOINT = "https://qlever.dev/api/wikidata"
OUT = Path("dl/wikidata/points.csv")
RAW = Path("dl/wikidata/raw")
FAILED = "An error has occurred while exporting"  # QLever appends this to a cut-off result
QUERY = """PREFIX wdt: <http://www.wikidata.org/prop/direct/> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?i ?iso (SAMPLE(?p) AS ?pt) (SAMPLE(?en) AS ?len) (SAMPLE(?any) AS ?lany)
  (GROUP_CONCAT(DISTINCT STR(?d); separator=" ") AS ?ds) WHERE {
  ?i wdt:P1435 ?d ; wdt:P625 ?p ; wdt:P17 ?c . ?c wdt:P297 ?iso . FILTER(?iso = "{iso}" && REGEX(STR(?i), "{shard}$"))
  FILTER NOT EXISTS { ?i wdt:P1216 ?nhle }
  OPTIONAL { ?i rdfs:label ?en FILTER(LANG(?en) = "en") }
  OPTIONAL { ?i rdfs:label ?any }
} GROUP BY ?i ?iso"""
QID = re.compile(r"<http://www\.wikidata\.org/entity/(Q\d+)>")
POINT = re.compile(r"POINT\((-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?)\)")
LABEL = re.compile(r'"(.*)"(?:@[\w-]+)?')


def _query(*, iso: str, shard: str) -> str:
    for _ in range(10):  # QLever answers 429 when busy, not only when rate-limiting
        q = QUERY.replace("{iso}", iso).replace("{shard}", shard)
        r = post(ENDPOINT, data={"query": q}, headers={"Accept": "text/tab-separated-values"}, timeout=1800)
        if r.status_code != 429:
            break
        time.sleep(60)
    r.raise_for_status()
    r.encoding = "utf-8"
    time.sleep(5)
    if FAILED in r.text[-2000:]:
        raise RuntimeError(f"{iso}{shard}: QLever cut the result off")
    return r.text


def main() -> None:
    """Write every designated, located item in a covered country to the CSV."""
    RAW.mkdir(parents=True, exist_ok=True)
    text = ""
    for cc in sorted(COUNTRIES - {"hu", "nl"}):
        raw = RAW / f"{cc}.tsv"
        if not raw.exists():
            try:
                body = _query(iso=cc.upper(), shard="")
            except RuntimeError:  # too big for one export: one query per last QID digit
                parts = [_query(iso=cc.upper(), shard=str(d)) for d in range(10)]
                body = parts[0] + "".join(t.split("\n", 1)[1] for t in parts[1:])
            raw.write_text(body, encoding="utf-8")
            print(f"  {cc}: {body.count(chr(10)) - 1} rows", flush=True)
        text += raw.read_text(encoding="utf-8").split("\n", 1)[1]
    rows = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "country", "lat", "lon", "label", "designations"])
        for row in rows:
            if len(row) != 6:
                skipped += 1
                continue
            i, iso, pt, en, anyl, ds = row
            q, p, cc = QID.fullmatch(i), POINT.fullmatch(pt), iso.strip('"').lower()
            if cc in ("hu", "nl") or cc not in COUNTRIES:
                continue
            if not q or not p or not -90 <= float(p[2]) <= 90 or not -180 <= float(p[1]) <= 180:
                skipped += 1
                continue
            lab = LABEL.fullmatch(en or anyl)
            w.writerow([q[1], cc, round(float(p[2]), 6), round(float(p[1]), 6), lab[1] if lab else "",
                        " ".join(re.findall(r"entity/(Q\d+)", ds))])  # fmt: skip
            n += 1
    print(f"🏛️ {n} points -> {OUT}; {skipped} skipped for a malformed row, id or coordinate")


if __name__ == "__main__":
    main()
