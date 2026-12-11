"""Count points over 20 robust sigma in every FPP fit window, since triceratops_fpp keeps any quality-0 point and one
such point can carry the whole likelihood. A rerun is listed only where the window's own mid-transit depth is under
GUARD sigma per point, so the clip cannot remove a real eclipse.
Arguments: FPP_DIR"""

import glob
import json
import sys

import numpy as np

from culprit_census.fpp.clipped_family import CLIP
from culprit_census.fpp.triceratops_fpp import NEA, _lc, _tap, _window

GUARD = 5.0


def main() -> None:
    """Print each fitted KOI's outlier count and largest deviation beside its recorded FPP."""
    runs = {}
    for path in sorted(glob.glob(f"{sys.argv[1]}/*.jsonl")):
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                if "error" not in r:
                    runs[(r["koi"], r["culprit"])] = r["fpp"]
    kois = ",".join(sorted({f"'{k}'" for k, _ in runs}))
    eph = {r["kepoi_name"]: r for r in _tap(NEA, query="SELECT kepoi_name, koi_period, koi_time0bk, koi_duration "
                                            f"FROM cumulative WHERE kepoi_name IN ({kois})")}  # fmt: skip
    hit = 0
    for (koi, culprit), fpp in sorted(runs.items()):
        e = eph[koi]
        ph, f, err = _window(
            _lc(culprit), P=float(e["koi_period"]), t0=float(e["koi_time0bk"]), dur_h=float(e["koi_duration"])
        )
        z = np.abs(f - 1.0) / err
        n = int((z >= CLIP).sum())
        mid = np.abs(ph) < float(e["koi_duration"]) / 24.0 / 4  # the central half of the transit
        ratio = (1.0 - float(np.median(f[mid]))) / err
        rerun = n > 0 and ratio < GUARD
        hit += rerun
        dips = int(((z >= CLIP) & (f < 1)).sum())
        print(f"{koi} {culprit}: points {len(z)}, over {CLIP:.0f} sigma {n} ({dips} dips), max {z.max():.0f}, "
              f"depth/scatter {ratio:.2f}, fpp {fpp:.4g}{'  RERUN' if rerun else ''}")  # fmt: skip
    print(f"fits {len(runs)}, clipped reruns {hit}")


if __name__ == "__main__":
    main()
