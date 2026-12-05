"""Run triceratops_fpp's TRICERATOPS call for one scenario family, so families run on separate cores; the reseeded
draws differ from the single-process run but are statistically equivalent. Nearby-star scenarios cannot be dropped.
Arguments: VETTING_TXT CENSUS_JSONL GAIA_CSV OUT_JSONL OUT_PREFIX FAMILY KOI…"""

import sys

from culprit_census.fpp import triceratops_fpp as fpp

FAMILIES = ("TP", "EB", "PTP", "PEB", "STP", "SEB", "DTP", "DEB", "BTP", "BEB")


class _Family(fpp.target):
    def calc_probs(self, *args, **kwargs) -> None:
        kwargs["drop_scenario"] = [f for f in FAMILIES if f != FAMILY]
        super().calc_probs(*args, **kwargs)
        self.probs.assign(lnZ=self.lnZ).to_csv(f"{PREFIX}_{self.ID}_{FAMILY}.csv", index=False)


if __name__ == "__main__":
    FAMILY = sys.argv.pop(6)
    PREFIX = sys.argv.pop(5)
    if FAMILY not in FAMILIES:
        raise SystemExit(f"unknown family {FAMILY}")
    setattr(fpp, "target", _Family)  # noqa: B010 ty rejects it
    fpp.main()
