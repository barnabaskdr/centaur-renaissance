"""ATLAS forced photometry of 6733428488637673984's 2017-03 infrared fade, frozen in probe.md on 2026-11-14 before any
of it is fetched: optical_fade_2017.py's rule on ATLAS o and c reduced-image magnitudes, plus whether any point falls on
the fade itself, the gap ASAS-SN left between MJD 57839.315 and 57843.309.
Usage: atlas_forced_photometry.py RA DEC OUT_TXT   (needs ATLAS_FORCEDPHOT_TOKEN; OUT_TXT keeps the server's table)"""

import os
import statistics as st
import sys
import time
from pathlib import Path

import httpx

from neowise_collisions.eclipse_2017.optical_fade_2017 import DIM_MAG, DIM_SIG, FADE, NEAR_D, SEASON_D

QUEUE = "https://fallingstar-data.com/forcedphot/queue/"
GAP = (57839.315, 57843.309)  # ASAS-SN V's last point before and first after the fade
MAX_ERR = 0.1


def _fetch(ra: float, dec: float) -> str:
    auth = {"Authorization": f"Token {os.environ['ATLAS_FORCEDPHOT_TOKEN']}", "Accept": "application/json"}
    with httpx.Client(headers=auth, timeout=120) as c:
        job = {"ra": ra, "dec": dec, "mjd_min": FADE[0] - SEASON_D, "mjd_max": FADE[1] + SEASON_D,
               "use_reduced": True, "send_email": False}  # fmt: skip
        while (r := c.post(QUEUE, data=job)).status_code == 429:
            time.sleep(60)
        r.raise_for_status()
        task = r.json()["url"]
        while not (s := c.get(task).json()).get("finishtimestamp"):
            time.sleep(15)
        if not s.get("result_url"):
            raise RuntimeError(f"ATLAS task ended without a result: {s.get('error_msg', '')}")
        text = c.get(s["result_url"]).text
        c.delete(task)
        return text


def main() -> None:
    """Fetch ATLAS photometry around the fade, print every window point, each band's baseline and the call."""
    ra, dec, out = float(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    if not out.exists():
        out.write_text(_fetch(ra, dec))
    lines = out.read_text().splitlines()
    head = lines[0].lstrip("#").split()
    rows = [dict(zip(head, ln.split(), strict=True)) for ln in lines[1:] if ln.strip()]
    pts = [(float(r["MJD"]), float(r["m"]), float(r["dm"]), r["F"]) for r in rows
           if r["err"] == "0" and 0 < float(r["dm"]) < MAX_ERR and float(r["m"]) > 0]  # fmt: skip
    print(f"ATLAS: {len(rows)} rows, {len(pts)} kept (err flag 0, dm under {MAX_ERR}, positive m)")
    lo, hi = FADE[0] - NEAR_D, FADE[1] + NEAR_D
    calls, inside = [], 0
    for band in ("o", "c"):
        mine = [p for p in pts if p[3] == band]
        base = [m for t, m, _, _ in mine if not lo <= t <= hi]
        win = sorted(p for p in mine if lo <= p[0] <= hi)
        if len(base) < 10 or not win:
            print(f"ATLAS {band}: {len(win)} points in MJD {lo:.1f}-{hi:.1f}, {len(base)} baseline; uncovered")
            continue
        med = st.median(base)
        sig = 1.4826 * st.median(abs(m - med) for m in base)
        print(f"ATLAS {band}: baseline {med:.3f} (scatter {sig:.3f}, {len(base)} points)")
        dim = 0
        for t, m, e, _ in win:
            d = m - med
            is_dim = d >= DIM_MAG and d >= DIM_SIG * (sig**2 + e**2) ** 0.5
            dim += is_dim
            inside += GAP[0] < t < GAP[1]
            tag = (" dim" if is_dim else "") + (" in gap" if GAP[0] < t < GAP[1] else "")
            print(f"  MJD {t:.4f}: {m:.3f} ± {e:.3f} ({d:+.3f}){tag}")
        calls.append("dims" if dim else "holds")
    call = (
        "dims" if "dims" in calls else "uncovered" if not calls else "holds in gap" if inside else "holds outside gap"
    )
    print(f"Call: {call} (decides); {inside} point(s) in the ASAS-SN gap")


if __name__ == "__main__":
    main()
