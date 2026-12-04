"""Bin NEOWISE single exposures into ~6-month visits; print per-visit median W1, W2, W1-W2."""

import csv
import statistics as st
import sys
from datetime import datetime, timedelta

rows = [r for r in csv.DictReader(open(sys.argv[1]))]


def ok(r: dict[str, str]) -> bool:
    """Return whether an exposure has numeric W1 and W2 magnitudes."""
    try:
        float(r["w1mpro"])
        float(r["w2mpro"])
    except Exception:
        return False
    return (
        r["qual_frame"] in ("5", "10")
        and r["cc_flags"][:2] == "00"
        and float(r["qi_fact"]) >= 0.9
        and float(r["saa_sep"]) > 0
        and r["moon_masked"][:2] == "00"
        and r["nb"] == "1"
    )


good = sorted([r for r in rows if ok(r)], key=lambda r: float(r["mjd"]))
print(f"rows {len(rows)} good {len(good)}")
visits = []
cur = []
for r in good:
    if cur and float(r["mjd"]) - float(cur[-1]["mjd"]) > 30:
        visits.append(cur)
        cur = []
    cur.append(r)
if cur:
    visits.append(cur)
print("date        n   W1     W2    W1-W2")
for v in visits:
    m = st.median(float(r["mjd"]) for r in v)
    w1 = st.median(float(r["w1mpro"]) for r in v)
    w2 = st.median(float(r["w2mpro"]) for r in v)
    d = (datetime(1858, 11, 17) + timedelta(days=m)).date()
    print(f"{d} {len(v):3d} {w1:6.3f} {w2:6.3f} {w1 - w2:6.3f}")
