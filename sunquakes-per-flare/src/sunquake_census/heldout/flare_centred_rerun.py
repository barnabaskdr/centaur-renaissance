"""development_rerun.py with the map centred on the reference (HEK flare) position, not the largest Doppler jump near
it, which is still measured. Fetch, null and scoring rules are unchanged, so its maps compare one-to-one with
development_rerun.py's jump-centred maps of the same rows. Frozen in probe.md before any window is mapped.
Usage: flare_centred_rerun.py PLAN_YAML KERNELS_YAML OUT_DIR SCRATCH"""

import sys
from pathlib import Path

from sunquake_census.heldout import blind_recovery_test as blind
from sunquake_census.heldout import development_rerun as dev

LOCALISE = blind._localise


def _at_ref(files: list[Path], recs: list[dict], i0: int, ref: tuple[float, float]) -> tuple[float, float, float]:
    return ref[0], ref[1], LOCALISE(files, recs, i0, ref)[2]


if __name__ == "__main__":
    vars(blind)["_localise"] = _at_ref
    dev.run(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
