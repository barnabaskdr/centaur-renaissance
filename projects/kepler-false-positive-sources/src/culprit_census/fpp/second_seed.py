"""Rerun each KOI's recorded FPP method with a second seed: clipped_family's clipped fit for the KOIs the outlier scan
sent there, family_split's for the rest, one scenario family per process; clipped_combine combines the families.
The call is frozen in probe.md.
Arguments: clip|split VETTING_TXT CENSUS_JSONL GAIA_CSV OUT_JSONL OUT_PREFIX FAMILY KOI…"""

import sys

from culprit_census.fpp import clipped_family as fpp_clip
from culprit_census.fpp import family_split as fpp_split
from culprit_census.fpp import triceratops_fpp as fpp

SEED2 = 20261116  # the first seed, 20261113, plus three

if __name__ == "__main__":
    mode = sys.argv.pop(1)
    module = {"clip": fpp_clip, "split": fpp_split}[mode]
    vars(module)["FAMILY"], vars(module)["PREFIX"] = sys.argv.pop(6), sys.argv.pop(5)
    if module.FAMILY not in fpp_split.FAMILIES:
        raise SystemExit(f"unknown family {module.FAMILY}")
    vars(fpp)["SEED"] = SEED2
    setattr(fpp, "target", fpp_clip._Clipped if mode == "clip" else fpp_split._Family)  # noqa: B010 ty rejects it
    fpp.main()
