"""Mapped extraction for the Europe mine test: OSM mineshafts, adits and quarries per flag country from Overpass
(`out center`, so a way or relation is its centre point), as dl/extraction/osm/<cc>.csv, and Maus et al. 2022's global
mining polygons v2 (PANGAEA 942325) as dl/extraction/global_mining_polygons_v2.gpkg. Run from the probe folder."""

import time
from pathlib import Path

import pandas as pd
from requests import get, post

DL = Path("dl/extraction")
FLAGS = Path("out/europe_flag_vetting.csv")
MAUS = "https://download.pangaea.de/dataset/942325/files/global_mining_polygons_v2.gpkg"
ENDPOINTS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")
HEADERS = {"User-Agent": "research-probe/1.0"}
QUERY = """[out:csv(::type,::id,::lat,::lon,man_made,landuse;true;",")][timeout:900];
area["ISO3166-1"="{iso}"][admin_level=2]->.a;
(nwr["man_made"~"^(mineshaft|adit)$"](area.a);nwr["landuse"="quarry"](area.a););out center;"""


def _overpass(*, iso: str) -> str:
    for attempt in range(40):  # the public instances answer 429/502/504 when at capacity
        url = ENDPOINTS[attempt % len(ENDPOINTS)]
        r = post(url, data={"data": QUERY.replace("{iso}", iso)}, headers=HEADERS, timeout=1200)
        if r.status_code == 200 and r.text.startswith("@type"):
            return r.text
        time.sleep(60)
    raise RuntimeError(f"{iso}: Overpass did not answer")


def main() -> None:
    """Fetch the OSM extraction points of every country holding a STEADY flag, then the Maus polygons."""
    (DL / "osm").mkdir(parents=True, exist_ok=True)
    flags = pd.read_csv(FLAGS)
    for cc in sorted(flags.loc[flags["verdict"] == "STEADY", "country"].unique()):
        path = DL / "osm" / f"{cc}.csv"
        if not path.exists():
            text = _overpass(iso=cc.upper())
            path.write_text(text, encoding="utf-8")
            print(f"  {cc}: {text.count(chr(10)) - 1} features", flush=True)
    gpkg = DL / "global_mining_polygons_v2.gpkg"
    if not gpkg.exists():
        r = get(MAUS, headers=HEADERS, timeout=600)
        r.raise_for_status()
        gpkg.write_bytes(r.content)


if __name__ == "__main__":
    main()
