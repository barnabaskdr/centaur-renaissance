"""Fetch Gaia DR3 teff_gspphot for a list of source_ids from ARI's TAP mirror, the hot-star cut's input.

The cut is robust_baseline_vetting.py's. Usage: gaia_temperatures.py SIDS_TXT OUT_CSV. Writes source_id,teff_gspphot; a
star with no astrophysical parameters is absent."""

import csv
import io
import sys
import time
from pathlib import Path

import httpx

TAP = "https://gaia.ari.uni-heidelberg.de/tap/sync"
CHUNK = 400


def _query(query: str) -> str:
    for attempt in range(5):
        try:
            r = httpx.post(
                TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}, timeout=120
            )
            r.raise_for_status()
            return r.text
        except httpx.HTTPError:
            if attempt == 4:
                raise
            time.sleep(10)
    raise RuntimeError("the TAP retries ended without a result")


def main() -> None:
    """Query in chunks and write one CSV."""
    sids = Path(sys.argv[1]).read_text().split()
    rows = []
    for at in range(0, len(sids), CHUNK):
        part = ",".join(sids[at : at + CHUNK])
        query = f"SELECT source_id, teff_gspphot FROM gaiadr3.astrophysical_parameters WHERE source_id IN ({part})"
        rows += list(csv.DictReader(io.StringIO(_query(query))))
    with open(sys.argv[2], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source_id", "teff_gspphot"])
        w.writeheader()
        w.writerows({"source_id": x["source_id"], "teff_gspphot": x["teff_gspphot"]} for x in rows)
    print(f"{len(rows)} of {len(sids)} stars have astrophysical parameters")


if __name__ == "__main__":
    main()
