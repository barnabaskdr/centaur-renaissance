"""Refit 6733428488637673984's unTimely colour temperature against a brighter post-event photosphere (frozen in probe.md
2026-12-02): pre-step epochs as baseline, the Gaia RP rise subtracted from both bands, dust_temperature.py's draws and
calls.
Usage: dust_photosphere_refit.py RESULTS_DIR   (RESULTS_DIR is results/search-2026-10)"""

import csv
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

from neowise_collisions.vetting.dust_temperature import DRAWS, HOT, SEED, WARM, ZP_JY, _temp

SID = "6733428488637673984"
MJD_GAIA = 55197.0  # Gaia obs_time is BJD(TCB) - 2455197.5
PRE_END = 57800.0  # baseline: unTimely epochs before the 2017 occultation
POST_START = 58200.0  # after the W2 step, between MJD 58008 and 58204
QUIET = (56900.0, 57700.0)  # Gaia's 2014-2016 level
RP_AFTER = 58000.0  # Gaia RP after the occultation's egress


def _call(lo16: float, *, hi84: float) -> str:
    if lo16 > HOT:
        return "hot"
    if hi84 < WARM[0]:
        return "cool"
    return "warm" if WARM[0] <= lo16 and hi84 <= WARM[1] else "unconstrained"


def main() -> None:
    """Print the photosphere's RP rise and the colour temperature with and without subtracting it."""
    res = Path(sys.argv[1])
    log = (res / "vet-2026-11-11/dust_untimely.log").read_text()
    block = log.split(f"{SID}:")[0].split("\n\n")[-1]
    E = [
        (float(m[1]), float(m[2]), float(m[3]))
        for m in re.finditer(r"MJD (\d+) \S+\s*: W1 ([\d.]+) W2 ([\d.]+)", block)
    ]
    pre = [e for e in E if e[0] < PRE_END]
    post = [e for e in E if e[0] >= POST_START]
    g = list(csv.DictReader((res / f"gaia-dr4-2026-12-02/gaia_dr4_epoch_{SID}.csv").open()))
    rp = [(float(r["rp_obs_time"]) + MJD_GAIA, float(r["rp_flux"])) for r in g if r["rp_flux"] and r["rp_obs_time"]]
    before = [f for t, f in rp if QUIET[0] < t < QUIET[1]]
    after = [f for t, f in rp if t > RP_AFTER]
    rise = st.median(after) / st.median(before) - 1
    print(f"Gaia RP: {len(before)} transits 2014-2016, {len(after)} after MJD {RP_AFTER:.0f}; rise {100 * rise:.1f}%")
    print(f"unTimely: {len(pre)} pre-step epochs, {len(post)} post-step epochs")
    for label, f in (("baseline only", 0.0), ("photosphere subtracted", rise)):
        rng = np.random.default_rng(SEED)
        ex, draws = [], []
        for b in (0, 1):
            fo = [ZP_JY[b] * 10 ** (-0.4 * e[b + 1]) for e in pre]
            fi = [ZP_JY[b] * 10 ** (-0.4 * e[b + 1]) for e in post]
            sig = 1.4826 * float(st.median(abs(x - st.median(fo)) for x in fo)) * (1 / len(fi) + 1 / len(fo)) ** 0.5
            ex.append(float(st.median(fi) - (1 + f) * st.median(fo)))
            draws.append(ex[-1] + sig * rng.standard_normal(DRAWS))
        t0 = float(_temp(np.array([ex[0] / ex[1]]))[0]) if ex[0] > 0 and ex[1] > 0 else float("nan")
        ts = _temp(np.where(draws[1] > 0, draws[0] / draws[1], -1.0))
        lo16, hi84 = np.nanpercentile(np.where(np.isnan(ts), 0.0, ts), [16, 84])
        print(f"{label}: excess W1 {1e3 * ex[0]:.2f} mJy, W2 {1e3 * ex[1]:.2f} mJy; T {t0:.0f} K "
              f"(16-84%: {lo16:.0f}-{hi84:.0f}); {_call(float(lo16), hi84=float(hi84))}")  # fmt: skip


if __name__ == "__main__":
    main()
