"""Run the frozen T10 Ks-history test (probe.md "Cause battery"): VVVX epoch Ks from VIRAC2 at the ESO archive.

The rule needs 20 or more VIRAC2 sources within 2′ with Ks epochs on both sides of the event; with none, it is
untestable and the script stops before any Ks value is read. Usage: ks_history_virac.py RA DEC"""

import csv
import io
import sys

import httpx

TAP = "https://archive.eso.org/tap_cat/sync"
TABLE = "safcat.VVVX_VIRAC_V2_SOURCES"
FIELD_DEG = 2 / 60
MIN_FIELD = 20


def _tap(adql: str) -> list[dict[str, str]]:
    r = httpx.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, timeout=600)
    r.raise_for_status()
    return list(csv.DictReader(io.StringIO(r.text)))


def main() -> None:
    """Print VIRAC2's coverage of the star and the call."""
    ra, dec = map(float, sys.argv[1:3])
    n = int(float(_tap(f"SELECT COUNT(*) AS n FROM {TABLE} WHERE 1=CONTAINS(POINT('ICRS', ra, de), "
                       f"CIRCLE('ICRS', {ra}, {dec}, {FIELD_DEG}))")[0]["n"]))  # fmt: skip
    band = _tap(f"SELECT MIN(de) AS lo, MAX(de) AS hi FROM {TABLE} WHERE ra BETWEEN {ra - 0.3} AND {ra + 0.3}")[0]
    print(f"T10 Ks history at {ra}, {dec}: {n} VIRAC2 sources within 2′; VIRAC2 at RA ±0.3° spans Dec "
          f"{band['lo'] or 'none'} to {band['hi'] or 'none'}")  # fmt: skip
    if n < MIN_FIELD:
        print(f"  → under {MIN_FIELD} sources: the star lies outside VVV/VVVX epoch coverage; untestable")
        return
    print("  → covered: the light-curve comparison has to be written before the Ks values are read")


if __name__ == "__main__":
    main()
