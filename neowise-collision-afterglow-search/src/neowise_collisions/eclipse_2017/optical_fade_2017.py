"""The optical check of 6733428488637673984's 2017-03 infrared fade, fixed in probe.md on 2026-11-14 before its data is
read: do ASAS-SN V or g points on or near those two days sit below the star's own level that season?
Usage: optical_fade_2017.py RA DEC   (prints every point in the window, the season baseline and the call)"""

import statistics as st
import sys

from pyasassn.client import SkyPatrolClient

FADE = (57839.8, 57840.9)  # MJD of the NEOWISE exposures
NEAR_D = 3.0  # days either side still counted as on the fade
SEASON_D = 120.0  # days either side for the baseline, the fade window excluded
DIM_MAG, DIM_SIG = 0.3, 3.0  # a point counts as dim when this much and this many sigma fainter


def main() -> None:
    """Print ASAS-SN points around the fade and call whether the optical light dimmed."""
    ra, dec = float(sys.argv[1]), float(sys.argv[2])
    sp = SkyPatrolClient()
    cat = sp.cone_search(ra_deg=ra, dec_deg=dec, radius=3.0, units="arcsec", catalog="master_list")
    if cat is None or len(cat) == 0:
        print("ASAS-SN: no source within 3 arcsec; uncovered")
        return
    lc = sp.query_list([int(cat.iloc[0]["asas_sn_id"])], catalog="master_list", id_col="asas_sn_id", download=True,
                       threads=1)  # fmt: skip
    lo, hi = FADE[0] - NEAR_D, FADE[1] + NEAR_D
    calls = []
    for band in ("V", "g"):
        pts = [(x.jd - 2400000.5, x.mag, x.mag_err, x.camera) for x in lc.data.itertuples()
               if x.phot_filter == band and x.quality == "G" and x.mag_err < 0.1]  # fmt: skip
        base = [m for t, m, _, _ in pts if FADE[0] - SEASON_D <= t <= FADE[1] + SEASON_D and not lo <= t <= hi]
        win = [p for p in pts if lo <= p[0] <= hi]
        if len(base) < 10 or not win:
            print(f"ASAS-SN {band}: {len(win)} points in MJD {lo:.1f}-{hi:.1f}, {len(base)} baseline; uncovered")
            continue
        med = st.median(base)
        sig = 1.4826 * st.median(abs(m - med) for m in base)
        print(f"ASAS-SN {band}: baseline {med:.3f} (scatter {sig:.3f}, {len(base)} points)")
        dim = 0
        for t, m, e, cam in sorted(win):
            d = m - med
            is_dim = d >= DIM_MAG and d >= DIM_SIG * (sig**2 + e**2) ** 0.5
            dim += is_dim
            print(f"  MJD {t:.3f} camera {cam}: {m:.3f} ± {e:.3f} ({d:+.3f}){' dim' if is_dim else ''}")
        calls.append("dims" if dim else "holds")
    print(f"Optical on the fade: {'dims' if 'dims' in calls else 'holds' if calls else 'uncovered'}")


if __name__ == "__main__":
    main()
