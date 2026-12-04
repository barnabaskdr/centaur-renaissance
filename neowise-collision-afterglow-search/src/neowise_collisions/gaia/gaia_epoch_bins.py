"""Print one Gaia DR3 star's epoch photometry in half-year bins from 2014.5: G and BP-RP medians. Usage: ROW_CSV."""

import csv
import re
import statistics as st
import sys

csv.field_size_limit(10**8)
r = next(csv.DictReader(open(sys.argv[1])))


def arr(k: str) -> list[float | None]:
    """Parse one epoch-photometry array column of the row into floats, None where empty."""
    return [float(x) if re.fullmatch(r"-?[\d.eE+-]+", x.strip()) else None for x in r[k].strip('()[]"').split(",")]


t, g, bp, rp = arr("g_transit_time"), arr("g_transit_mag"), arr("bp_mag"), arr("rp_mag")
rows = [(a, b, c, d) for a, b, c, d in zip(t, g, bp, rp, strict=False) if a is not None and b is not None]
print("n", len(rows))
for y0 in [2014.5 + 0.5 * k for k in range(6)]:
    s = [x for x in rows if y0 <= 2010.0 + x[0] / 365.25 < y0 + 0.5]
    if s:
        c = [x[2] - x[3] for x in s if x[2] is not None and x[3] is not None]
        print(
            f"{y0:.1f}-{y0 + 0.5:.1f} n={len(s)} G_med={st.median(x[1] for x in s):.3f} BP-RP_med={st.median(c):.3f}"
            if c
            else f"{y0} n={len(s)}"
        )
