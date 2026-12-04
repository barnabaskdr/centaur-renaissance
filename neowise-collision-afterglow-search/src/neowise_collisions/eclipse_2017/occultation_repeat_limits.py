"""Which periods a repeat of the 2017 occultation of 6733428488637673984 would have shown (exploratory).

A period is excluded when some other cycle puts at least MIN_POINTS normal-brightness ASAS-SN V3 (V or g), Gaia DR4 G or
Harvard plate (DASCH, 1889-1989) points inside the shifted deep window. Usage: occultation_repeat_limits.py RESULTS_DIR
"""

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord, get_sun
from astropy.time import Time

from neowise_collisions.archives_2017.dasch_plate_eclipses import BAD, NORMAL_BAND, TARGET, _rows

SID = "6733428488637673984"
DEEP = (57845.0, 57915.0)  # every survey's star below 0.5% (asassn_sky_patrol.py's stack window)
NORMAL = 0.8  # a point at 80% of its camera's median level or more is normal
MIN_POINTS = 3
PERIODS = np.arange(100.0, 120 * 365.25, 0.5)  # days; the plates start in 1889
MJD_GAIA = 55197.0
INGRESS = 57833.0  # Gaia's first dimmed transit, 20-21 March 2017
P_MAX = 10.95 * 365.25  # circular-orbit ceiling from occulter_geometry.py's limb-darkened speed floor
STAR = SkyCoord(ra=278.2758, dec=-36.1203, unit="deg")


def _points(res: Path) -> np.ndarray:
    text = (res / f"asassn-v3-2026-12-02/asassn_v3_{SID}.csv").read_text().splitlines()
    rows = list(csv.DictReader(x for x in text if not x.startswith("#")))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["band"], r["camera"])].append((float(r["bjd"]) - 2400000.5, float(r["flux"])))
    t = []
    for pts in groups.values():
        out = [f for m, f in pts if not DEEP[0] - 30 < m < DEEP[1] + 30]
        if len(out) < 20:
            continue
        level = st.median(out)
        t += [m for m, f in pts if f >= NORMAL * level]
    g = list(csv.DictReader((res / f"gaia-dr4-2026-12-02/gaia_dr4_epoch_{SID}.csv").open()))
    g = [(float(r["g_obs_time"]) + MJD_GAIA, float(r["g_flux"])) for r in g if r["g_flux"] and r["g_obs_time"]]
    level = st.median(f for m, f in g if not DEEP[0] - 30 < m < DEEP[1] + 30)
    t += [m for m, f in g if f >= NORMAL * level]
    lc = res / f"cause-2026-12/dasch/lc_{TARGET['ref_number']}.json"
    plates = [(float(r["date_jd"]) - 2400000.5, float(r["magcal_magdep"])) for r in _rows(json.loads(lc.read_text()))
              if r["magcal_magdep"] and not int(r["aflags"] or 0) & BAD]  # fmt: skip
    normal = st.median(m for _, m in plates)
    t += [d for d, m in plates if abs(m - normal) <= NORMAL_BAND]
    return np.sort(np.array(t))


def main() -> None:
    """Print the excluded share of periods by range and the longest unexcluded spans."""
    t = _points(res=Path(sys.argv[1]))
    print(f"{len(t)} normal points, MJD {t[0]:.0f}-{t[-1]:.0f}")
    excluded = np.zeros(len(PERIODS), dtype=bool)
    mid, half = (DEEP[0] + DEEP[1]) / 2, (DEEP[1] - DEEP[0]) / 2
    for c in range(0, len(PERIODS), 500):
        p = PERIODS[c : c + 500, None]
        n = np.rint((t[None, :] - mid) / p)
        inside = (n != 0) & (np.abs(t[None, :] - mid - n * p) < half)
        cycles = [np.unique(row[ins]) for row, ins in zip(n, inside, strict=True)]
        excluded[c : c + 500] = [
            any(np.count_nonzero(row[ins] == k) >= MIN_POINTS for k in cyc)
            for row, ins, cyc in zip(n, inside, cycles, strict=True)
        ]
    for lo, hi in ((100, 365.25), (365.25, 3 * 365.25), (3 * 365.25, 6 * 365.25), (6 * 365.25, 10 * 365.25),
                   (10 * 365.25, 15 * 365.25), (15 * 365.25, 30 * 365.25), (30 * 365.25, 60 * 365.25),
                   (60 * 365.25, 120 * 365.25)):  # fmt: skip
        m = (PERIODS >= lo) & (PERIODS < hi)
        print(f"periods {lo / 365.25:.2f}-{hi / 365.25:.2f} yr: {excluded[m].mean():.1%} excluded")
    spans, start = [], None
    for p, e in zip(PERIODS, excluded, strict=True):
        if not e and start is None:
            start = p
        if e and start is not None:
            spans.append((start, p))
            start = None
    if start is not None:
        spans.append((start, PERIODS[-1]))
    print(f"allowed spans: {len(spans)}, {sum(b - a for a, b in spans) / 365.25:.2f} yr of 120")
    for a, b in spans:
        if b - a >= 0.5 * 365.25 or a < P_MAX:
            print(f"  allowed: {a / 365.25:.3f}-{b / 365.25:.3f} yr")
    below = [(a, min(b, P_MAX)) for a, b in spans if a < P_MAX]
    print(f"allowed below the circular ceiling {P_MAX / 365.25:.2f} yr: {sum(b - a for a, b in below) / 365.25:.3f} yr")
    for a, b in below:
        lo, hi = (Time(INGRESS + x, format="mjd").to_value("iso", subfmt="date") for x in (a, b))
        print(f"  P {a / 365.25:.2f}-{b / 365.25:.2f} yr: next ingress {lo} to {hi}")
    for day in ("2026-11-15", "2026-12-15", "2027-01-15", "2027-02-15", "2027-03-15", "2027-04-15"):
        sun = get_sun(Time(day))  # geocentric; compare plain RA/Dec, since a frame transform moves the Sun to infinity
        print(f"  {day}: star {STAR.separation(SkyCoord(ra=sun.ra, dec=sun.dec)).deg:.0f} deg from the Sun")


if __name__ == "__main__":
    main()
