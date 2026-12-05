"""Rerun triceratops_fpp unchanged on named KOIs and save TRICERATOPS's per-scenario table, which it does not keep.
Frozen in probe.md on 2026-11-15 before any rerun, for the two candidates whose FPP is exactly 0.
Arguments: VETTING_TXT CENSUS_JSONL GAIA_CSV OUT_JSONL OUT_PREFIX KOI…"""

import sys

from culprit_census.fpp import triceratops_fpp as fpp


class _Saving(fpp.target):
    def calc_probs(self, *args, **kwargs) -> None:
        super().calc_probs(*args, **kwargs)
        self.probs.assign(lnZ=self.lnZ).to_csv(f"{PREFIX}_{self.ID}.csv", index=False)


if __name__ == "__main__":
    PREFIX = sys.argv.pop(5)
    setattr(fpp, "target", _Saving)  # noqa: B010 ty rejects it
    fpp.main()
