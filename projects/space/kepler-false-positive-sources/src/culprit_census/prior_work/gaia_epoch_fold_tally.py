"""Tally `out/dr4_epochs/fold.csv` over the 288 unflagged KOIs by subset, for the paper's Gaia epoch-fold paragraph.
Usage: gaia_epoch_fold_tally.py CATALOGUE
"""

import csv
import sys
from pathlib import Path

from culprit_census.prior_work.gaia_variability_tables import FLAGS

SEEN = ("detected", "clean")


def main() -> None:
    """Print testable and detected culprits and hosts for each subset of the unflagged KOIs."""
    with Path(sys.argv[1]).open(newline="") as fh:
        cat = {r["koi"]: r for r in csv.DictReader(fh)}
    with Path("out/dr4_epochs/fold.csv").open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if all(cat[r["koi"]][f] in ("", "0") for f in FLAGS)]
    gaia_only = {k for k, r in cat.items() if r["culprit"].startswith("gaia-")}
    subsets = {
        "unflagged": rows,
        "no Gaia period": [r for r in rows if r["gaia_period_match"] == "0"],
        "within 4 arcsec": [r for r in rows if float(r["sep_arcsec"]) < 4],
        "Gaia-only culprit": [r for r in rows if r["koi"] in gaia_only],
        "unfoldable": [r for r in rows if r["culprit_status"] == "unfoldable"],
    }
    for name, g in subsets.items():
        tc = sum(r["culprit_status"] in SEEN for r in g)
        dc = sum(r["culprit_status"] == "detected" for r in g)
        th = sum(r["host_status"] in SEEN for r in g)
        dh = sum(r["host_status"] == "detected" for r in g)
        print(f"{name}: {len(g)} KOIs; culprits testable {tc}, detected {dc}; hosts testable {th}, detected {dh}")
    print("hosts detected:", ", ".join(r["koi"] for r in rows if r["host_status"] == "detected"))


if __name__ == "__main__":
    main()
