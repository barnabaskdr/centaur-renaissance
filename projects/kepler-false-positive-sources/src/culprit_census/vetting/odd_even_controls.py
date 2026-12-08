"""Calibrate odd_even's test on the confirmed-planet controls: the same fold on each `host`-class control's host.
A planet has equal odd and even depths, so the rate above 3 sigma here is the test's false-alarm rate.
Arguments: CONTROLS_JSON CONTROLS_CLASSIFY_TXT"""

import csv
import json
import os
import re
import sys

import numpy as np
from astropy.io import fits

from culprit_census.vetting.odd_even import _depth, _fetch

HOST = re.compile(r"confirmed\s+(K\d+\.\d+).*-> host\s+host depth=(-?\d+)")


def main() -> None:
    """Print each control's odd-even sigma, then the counts above 3 sigma, split at 50,000 ppm host depth."""
    with open(sys.argv[1]) as fh2:
        res = {r["koi"]: r for r in json.load(fh2)}
    with open("data/cumulative.csv", newline="") as fh:
        koi = {r["kepoi_name"]: r for r in csv.DictReader(fh)}
    tally: dict[str, list[int]] = {}
    with open(sys.argv[2]) as fh2:
        for line in fh2:
            if not (m := HOST.match(line)):
                continue
            host = next(s["fname"] for s in res[m[1]]["srcs"] if s["dist"] == 0)
            fn, new = _fetch(host)
            if not fn:
                continue
            d = fits.open(fn)[1].data
            ok = np.isfinite(d["TIME"]) & np.isfinite(d["PSF_FLAT_FLUX"]) & (d["SAP_QUALITY"] == 0)
            t, f, r = d["TIME"][ok], d["PSF_FLAT_FLUX"][ok], koi[m[1]]
            args = {"period": float(r["koi_period"]), "t0": float(r["koi_time0bk"]), "w": float(r["koi_duration"]) / 24}
            odd, even = _depth(t, f=f, **args, parity=1), _depth(t, f=f, **args, parity=0)
            if new:
                os.remove(fn)
            diff = abs(odd[0] - even[0]) / np.hypot(odd[1], even[1])
            if np.isfinite(diff):
                key = "deep" if int(m[2]) > 50000 else "shallow"
                tally.setdefault(key, [0, 0])[0] += 1
                tally[key][1] += int(diff > 3)
                print(f"{m[1]} depth {m[2]} odd {odd[0]:.0f} even {even[0]:.0f} sigma {diff:.1f}")
    print(f"controls measured / above 3 sigma: {tally}")


if __name__ == "__main__":
    main()
