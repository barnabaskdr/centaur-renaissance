"""Run family_split's per-family TRICERATOPS call with points more than CLIP robust sigma from the baseline removed,
since single quality-0 outliers can carry the whole likelihood. Frozen in probe.md before any run.
Arguments: VETTING_TXT CENSUS_JSONL GAIA_CSV OUT_JSONL OUT_PREFIX FAMILY KOI…"""

import sys

import numpy as np

from culprit_census.fpp import triceratops_fpp as fpp
from culprit_census.fpp.family_split import FAMILIES

CLIP = 20.0


class _Clipped(fpp.target):
    def calc_probs(self, *args, **kwargs) -> None:
        z = np.abs(kwargs["flux_0"] - 1.0) / kwargs["flux_err_0"]
        keep = z < CLIP
        print(f"clipped {int((~keep).sum())} of {len(z)} points at {CLIP} sigma", flush=True)
        kwargs["time"], kwargs["flux_0"] = kwargs["time"][keep], kwargs["flux_0"][keep]
        kwargs["drop_scenario"] = [f for f in FAMILIES if f != FAMILY]
        super().calc_probs(*args, **kwargs)
        self.probs.assign(lnZ=self.lnZ).to_csv(f"{PREFIX}_{self.ID}_{FAMILY}.csv", index=False)


if __name__ == "__main__":
    FAMILY = sys.argv.pop(6)
    PREFIX = sys.argv.pop(5)
    if FAMILY not in FAMILIES:
        raise SystemExit(f"unknown family {FAMILY}")
    setattr(fpp, "target", _Clipped)  # noqa: B010 ty rejects it
    fpp.main()
