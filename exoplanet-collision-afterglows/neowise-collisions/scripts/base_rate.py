"""Apply an ASASSN-21qj-like brightening rule to binned NEOWISE light curves of random Gaia FGK dwarfs.

Rule: per-visit medians (quality-cut exposures); baseline = median of the 3 faintest-W2 visits;
flag if >=2 consecutive visits have W2 brighter than baseline by >= dmag AND W1-W2 reddens by >= 0.1."""

import sys
import csv
import statistics as st
from collections import defaultdict


def ok(r):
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


def visits(rs):
    rs = sorted(rs, key=lambda r: float(r["mjd"]))
    out = []
    cur = []
    for r in rs:
        if cur and float(r["mjd"]) - float(cur[-1]["mjd"]) > 30:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return [
        (
            st.median(float(r["mjd"]) for r in v),
            st.median(float(r["w1mpro"]) for r in v),
            st.median(float(r["w2mpro"]) for r in v),
            len(v),
        )
        for v in out
        if len(v) >= 3
    ]


def flag(V, dmag):
    if len(V) < 8:
        return None
    base = sorted(V, key=lambda v: -v[2])[:3]
    b2 = st.median(v[2] for v in base)
    bc = st.median(v[1] - v[2] for v in base)
    run = 0
    best = 0
    for v in V:
        if b2 - v[2] >= dmag and (v[1] - v[2]) - bc >= 0.1:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best >= 2


by = defaultdict(list)
for f in sys.argv[1:]:
    for r in csv.DictReader(open(f)):
        if ok(r):
            by[r["sid"]].append(r)
gaia = {r["source_id"]: r for r in csv.DictReader(open("data/gaia_fgk_all2533.csv"))}
print(f"stars with any good exposure: {len(by)} of {len(gaia)}")
for dmag in (0.1, 0.2, 0.3, 0.5):
    n = 0
    fl = []
    for sid, rs in by.items():
        V = visits(rs)
        f = flag(V, dmag)
        if f is None:
            continue
        n += 1
        if f:
            fl.append(sid)
    print(f"dmag {dmag}: evaluable {n}, flagged {len(fl)}", fl[:10])
# scatter of visit medians
sc = []
for sid, rs in by.items():
    V = visits(rs)
    if len(V) >= 8:
        sc.append(st.pstdev([v[2] for v in V]))
sc.sort()
print(
    "W2 visit-median rms: median %.3f, 90th pct %.3f, 99th %.3f"
    % (sc[len(sc) // 2], sc[int(0.9 * len(sc))], sc[int(0.99 * len(sc))])
)
# looser single-visit rule, to see the tail of the brightening distribution
for dmag in (0.1, 0.2, 0.3):
    fl = []
    for sid, rs in by.items():
        V = visits(rs)
        if len(V) < 8:
            continue
        b2 = st.median(v[2] for v in sorted(V, key=lambda v: -v[2])[:3])
        if max(b2 - v[2] for v in V) >= dmag:
            fl.append(sid)
    print(f"single-visit W2 brightening >= {dmag} (no colour cut): {len(fl)}", fl[:8])
