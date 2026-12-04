"""The field test of 6733428488637673984's 2017-04 fade, fixed in probe.md on 2026-11-14 before its data is read: do
field stars of similar W1 fade by the same day's end, as an instrumental cause would make them?
Usage: field_star_fade.py RA DEC   (prints the counts and the call)"""

import statistics as st
import sys
from collections import defaultdict

import httpx

from neowise_collisions.vetting.light_curve_review import ok
from neowise_collisions.vetting.single_candidate_vetting import _irsa

WINDOW = (57839.5, 57841.2)  # MJD of the visit
EARLY, LATE = 57840.05, 57840.5  # first exposures before, last exposures after
FIELD_AM, NEAR_W1, FADE, FADE_FRAC, MIN_FIELD = 6.0, 1.0, 0.5, 0.10, 10  # arcmin, mag, mag, fraction, stars
TARGET_W1 = 11.06  # its 2014-2017 baseline


def main() -> None:
    """Count field stars that fade across the visit and print the call."""
    ra, dec = float(sys.argv[1]), float(sys.argv[2])
    cone = f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {FIELD_AM / 60}))=1"
    cols = "allwise_cntr, mjd, w1mpro, w2mpro, qual_frame, cc_flags, nb, qi_fact, saa_sep, moon_masked"
    q = f"SELECT {cols} FROM neowiser_p1bs_psd WHERE {cone} AND mjd BETWEEN {WINDOW[0]} AND {WINDOW[1]} AND r_allwise < 3"
    with httpx.Client(timeout=300) as client:
        rows = _irsa(client, q=q)
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["allwise_cntr"] and r["w1mpro"] and ok(r):
            by[r["allwise_cntr"]].append(r)
    tested = faded = 0
    for rs in by.values():
        early = [float(r["w1mpro"]) for r in rs if float(r["mjd"]) < EARLY]
        late = [float(r["w1mpro"]) for r in rs if float(r["mjd"]) > LATE]
        if not early or not late or abs(st.median(early) - TARGET_W1) > NEAR_W1:
            continue
        tested += 1
        faded += st.median(late) - st.median(early) >= FADE
    call = "untested" if tested < MIN_FIELD else "instrumental" if faded / tested >= FADE_FRAC else "not instrumental"
    print(f"Field stars within {FIELD_AM}': {len(by)} sources, {tested} near W1 {TARGET_W1}, {faded} faded; {call}")


if __name__ == "__main__":
    main()
