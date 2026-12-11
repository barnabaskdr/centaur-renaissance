"""Look up each culprit and host in El-Badry et al. (2021)'s Gaia EDR3 wide-binary catalogue.
Descriptive only: no culprit is kept or dropped on it. A culprit listed as the host's bound companion means the signal
may be a planet or binary on a companion star, not a background star. Usage: elbadry_bound_pairs.py FITS CATALOGUE_CSV
"""

import csv
import json
import sys

import numpy as np
from astropy.io import fits

FLAGS = ("flag_leak", "flag_off_ephemeris", "flag_contradicted")
BOUND = 0.1  # El-Badry et al.'s R_chance_align cut for pairs more than 90% likely bound


def main() -> None:
    """Print the tallies and each listed culprit-host pair."""
    with fits.open(sys.argv[1], memmap=True) as hdul:
        data = hdul[1].data
        a, b = np.asarray(data["source_id1"]), np.asarray(data["source_id2"])
        chance, sep_au = np.asarray(data["R_chance_align"]), np.asarray(data["sep_AU"])
    hosts = {}
    with open("out/census_all.jsonl") as fh:
        for line in fh:
            d = json.loads(line)
            if d["srcs"]:
                hosts[d["koi"]] = int(min(d["srcs"], key=lambda s: s["dist"])["gaia"].split()[-1])
    with open(sys.argv[2], newline="") as fh:
        rows = list(csv.DictReader(fh))
    ids = {hosts[r["koi"]] for r in rows}
    inv = np.isin(a, list(ids)) | np.isin(b, list(ids))
    pairs: dict[int, list[tuple[int, float, float]]] = {}
    for i, j, r, s in zip(a[inv], b[inv], chance[inv], sep_au[inv], strict=True):
        for h, o in ((int(i), int(j)), (int(j), int(i))):
            if h in ids:
                pairs.setdefault(h, []).append((o, float(r), float(s)))
    kept = [r for r in rows if all(r[f] in ("", "0") for f in FLAGS)]
    for name, group in (("catalogue", rows), ("unflagged", kept)):
        listed = bound = other = 0
        for r in group:
            near = pairs.get(hosts[r["koi"]], [])
            mine = [p for p in near if p[0] == int(r["gaia_dr3"])]
            listed += bool(mine)
            bound += any(p[1] < BOUND for p in mine)
            other += any(p[0] != int(r["gaia_dr3"]) and p[1] < BOUND for p in near)
            if mine and name == "unflagged":
                p = mine[0]
                print(f'  {r["koi"]} culprit {r["culprit"]} at {r["sep_arcsec"]}": R_chance {p[1]:.3f}, {p[2]:.0f} AU')
        print(
            f"{name} {len(group)}: culprit listed as the host's wide-binary partner {listed}, "
            f"of them R_chance_align < {BOUND} {bound}; host with another bound partner {other}"
        )


if __name__ == "__main__":
    main()
