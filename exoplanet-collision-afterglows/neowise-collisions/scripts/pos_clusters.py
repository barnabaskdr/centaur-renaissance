"""Print NEOWISE detection counts and median mags by offset from a target, in 1-arcsec rings."""

import sys
import csv
import math
import statistics as st

ra0, de0 = float(sys.argv[2]), float(sys.argv[3])
rows = list(csv.DictReader(open(sys.argv[1])))
b = {}
for r in rows:
    d = math.hypot((float(r["ra"]) - ra0) * math.cos(math.radians(de0)), float(r["dec"]) - de0) * 3600
    b.setdefault(int(d), []).append(r)
for k in sorted(b):
    v = b[k]
    print(k, len(v), st.median(float(r["w1mpro"]) for r in v if r["w1mpro"]), st.median(float(r["mjd"]) for r in v))
