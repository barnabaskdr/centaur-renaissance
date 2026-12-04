"""Log Gaia DR4's variability classification of 6733428488637673984 (exploratory) from the bulk CDN file.

The TAP route refused anonymous queries (HTTP 429), so this reads `gaia_bulk_rows.py`'s VariClassifierResult parquet.
Usage: gaia_variability_class.py BULK_PARQUET"""

import sys
from pathlib import Path

import pyarrow.parquet as pq

SOURCE = 6733428488637673984


def main() -> None:
    """Print every classifier row the bulk file holds for the star."""
    path = Path(sys.argv[1])
    rows = pq.read_table(path).to_pylist()
    if any(int(x["source_id"]) != SOURCE for x in rows):
        raise ValueError(f"{path}: rows for another source")
    print(f"{path.name}: {len(rows)} row(s) for {SOURCE}")
    for x in rows:
        print("; ".join(f"{k} {v}" for k, v in x.items() if v is not None))


if __name__ == "__main__":
    main()
