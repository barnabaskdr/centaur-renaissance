"""Combine clipped_family's per-family scenario tables into each KOI's FPP, defined as TRICERATOPS does
(1 - TP - PTP - DTP over all scenarios), and read the frozen call.
Arguments: CLIP_DIR CENSUS_JSONL KOI…"""

import csv
import json
import math
import sys
from pathlib import Path

from culprit_census.fpp.family_split import FAMILIES
from culprit_census.fpp.triceratops_fpp import LIKELY, VALIDATED

PLANETS = ("TP", "PTP", "DTP")


def main() -> None:
    """Print each KOI's clipped FPP, call, best scenarios and planet lead."""
    kepid = {}
    with open(sys.argv[2]) as fh:
        for line in fh:
            rec = json.loads(line)
            kepid[rec["koi"]] = rec["kepid"]
    for koi in sys.argv[3:]:
        lnz = {}
        for fam in FAMILIES:
            with open(Path(sys.argv[1]) / f"scen_{kepid[koi]}_{fam}.csv") as fh:
                for r in csv.DictReader(fh):
                    z = float(r["lnZ"])
                    if math.isfinite(z) and r["scenario"] in (fam, fam + "x2P"):
                        lnz[r["scenario"]] = z
        top = max(lnz.values())
        w = {k: math.exp(v - top) for k, v in lnz.items()}
        fpp = 1.0 - sum(w.get(k, 0.0) for k in PLANETS) / sum(w.values())
        call = "validated" if fpp < VALIDATED else "likely planet" if fpp < LIKELY else "likely false positive"
        pl = max((k for k in lnz if k in (*PLANETS, "STP")), key=lnz.__getitem__)
        eb = max((k for k in lnz if "EB" in k), key=lnz.__getitem__)
        print(f"{koi}: FPP {fpp:.4g} ({call}); best planet {pl} {lnz[pl]:.2f}, best binary {eb} {lnz[eb]:.2f}, "
              f"lead {lnz[pl] - lnz[eb]:+.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
