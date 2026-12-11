"""Fetch the dated railway ways of the Carpathian basin from OpenHistoricalMap and the Duna and Tisza courses from OSM.
OHM's [date:] filter selects by edit time, not validity, so every railway way with a start_date is fetched and the
opening year is filtered in build_diffusion.py. River courses are present-day: the Tisza cut-offs are a known caveat.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.diffusion.fetch_network [OUT_DIR] [QUERY…]
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BBOX = "45.0,16.0,49.6,26.6"  # historical Hungary with a margin, in Overpass south,west,north,east order
OHM = "https://overpass-api.openhistoricalmap.org/api/interpreter"
OSM = "https://overpass-api.de/api/interpreter"
QUERIES = {
    "ohm_rail.json": (OHM, f'[out:json][timeout:280];way["railway"]["start_date"~"^18[0-7]"]({BBOX});out geom tags;'),
    "osm_rivers.json": (
        OSM,
        '[out:json][timeout:280];way["waterway"="river"]'
        f'["name"~"^(Duna|Tisza|Dunav|Donau|Dunaj|Dunaj / Duna|Donau / Dunaj)$"]({BBOX});out geom tags;',
    ),
}


def fetch(url: str, *, query: str) -> dict:
    """Post one Overpass query and return its JSON."""
    req = urllib.request.Request(
        url, data=urllib.parse.urlencode({"data": query}).encode(), headers={"User-Agent": "research-probe/0.1"}
    )
    with urllib.request.urlopen(req, timeout=300) as fh:
        return json.load(fh)


def main() -> int:
    """Fetch each wanted query into the output folder."""
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "dl/data")
    wanted = set(sys.argv[2:]) or set(QUERIES)
    out.mkdir(parents=True, exist_ok=True)
    for name, (url, query) in ((n, q) for n, q in QUERIES.items() if n in wanted):
        data = fetch(url, query=query)
        (out / name).write_text(json.dumps(data))
        print(f"{name}: {len(data['elements'])} ways")
        time.sleep(5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
