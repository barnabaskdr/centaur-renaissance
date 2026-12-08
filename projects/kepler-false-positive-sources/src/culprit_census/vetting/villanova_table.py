"""Rewrite the Villanova Kepler eclipsing-binary catalogue in the Kirk 2016 VizieR shape eclipsing_parents.py reads.
Positions come from the Kirk file, else from the Kepler Input Catalogue on VizieR (V/133/kic).
Usage: villanova_table.py VILLANOVA_CSV KIRK_TSV OUT_TSV
"""

import csv
import io
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

VIZ = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=V/133/kic&-out=KIC&-out=_RA&-out=_DE&KIC="
NUM = re.compile(r"[-+]?\d+(\.\d+)?")


def _kirk(path: str) -> dict[int, tuple[str, str]]:
    with open(path) as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh if line.strip() and not line.startswith("#")]
    return {int(r[0]): (r[4], r[5]) for r in rows[3:]}


def _one_kic(kic: int) -> tuple[int, tuple[str, str]] | None:
    with urllib.request.urlopen(VIZ + str(kic), timeout=120) as fh:
        for line in fh.read().decode().splitlines():
            parts = [p.strip() for p in line.split("\t")]
            if (
                len(parts) == 3
                and parts[0].isdigit()
                and int(parts[0]) == kic
                and all(NUM.fullmatch(p) for p in parts[1:])
            ):
                return kic, (parts[1], parts[2])
    return None


def _stellar(kics: list[int]) -> dict[int, tuple[str, str]]:
    with ThreadPoolExecutor(6) as pool:
        return dict(r for r in pool.map(_one_kic, kics) if r)


def main() -> None:
    """Write the converted catalogue and say how many rows lack a position."""
    vill, kirk_path, out_path = sys.argv[1:4]
    with open(vill) as fh:
        lines = [line for line in fh if not line.startswith("##")]
    rows = list(csv.DictReader(io.StringIO(lines[0].lstrip("#") + "".join(lines[1:]))))
    rows = [r for r in rows if r["KIC"].isdigit() and NUM.fullmatch(r["period"]) and NUM.fullmatch(r["bjd0"])]
    pos = _kirk(kirk_path)
    pos |= _stellar(sorted({int(r["KIC"]) for r in rows} - set(pos)))
    kept = [r for r in rows if int(r["KIC"]) in pos]
    with open(out_path, "w") as f:
        f.write("# Villanova Kepler EB catalogue in the Kirk 2016 shape\n" + "kic\tper\tbjd0\tmorph\tra\tdec\n" * 3)
        for r in kept:
            ra, dec = pos[int(r["KIC"])]
            f.write(f"{r['KIC']}\t{r['period']}\t{float(r['bjd0']) - 2400000 * (float(r['bjd0']) > 2e6)}\t")
            f.write(f"{r['morph']}\t{ra}\t{dec}\n")
    print(f"rows {len(rows)}, with a position {len(kept)}")


if __name__ == "__main__":
    main()
