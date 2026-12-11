"""Compare daily ANNO 'Nordlicht*' document counts with daily aa and with the NGDC aa* storm list."""

import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

lst, aafile, storms_file, y0, y1 = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    int(sys.argv[4]),
    int(sys.argv[5]),
)
rows = json.loads(lst.read_text())["rows"]
docs = Counter(r["date"] for r in rows if re.match(r"\d{4}-\d\d-\d\d$", str(r["date"])))
aa = {}
for line in aafile.read_text().splitlines():
    m = re.match(r"(\d{4})(\d\d)(\d\d)((?:\s*\d+){8})\s+([\d.]+)", line)
    if m and y0 <= int(m.group(1)) <= y1:
        aa[dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))] = float(m.group(5))
storms = []
for line in storms_file.read_text().splitlines():
    m = re.match(r"(\d{4})/(\d\d)/(\d\d)\s+\d+\s+\S+\s+\d+\s+\S+\s+\d+\s+(\d+)\s+(\d+)", line)
    if m and y0 <= int(m.group(1)) <= y1:
        storms.append((dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))), int(m.group(5))))
days = sorted(aa)
D = {d: docs.get(d.isoformat(), 0) for d in days}


def win(d, *, a, b):
    """Return the documents summed over days A to B after D."""
    return sum(D.get(d + dt.timedelta(k), 0) for k in range(a, b + 1))


out = {"days": len(days), "docs_total": sum(D.values()), "aa_storms": len(storms)}
# Recall: storms by aa* max class, with >=3 docs in the 5 days after onset.
classes = [(60, 100), (100, 150), (150, 10_000)]
out["recall"] = {}
for lo, hi in classes:
    s = [d for d, mx in storms if lo <= mx < hi]
    hit = [d for d in s if win(d, a=0, b=4) >= 3]
    out["recall"][f"aa*max {lo}-{hi}"] = {"storms": len(s), "with>=3docs_in_5d": len(hit)}
# Precision: burst days (>=4 docs) with an aa* storm onset or daily aa>=40 in the preceding 0-4 days.
bursts = [d for d in days if D[d] >= 4]
storm_days = {d for d, _ in storms}


def explained(d):
    """Return whether an aa* storm or aa of at least 40 fell in the five days to D."""
    return any((d - dt.timedelta(k)) in storm_days or aa.get(d - dt.timedelta(k), 0) >= 40 for k in range(0, 5))


out["burst_days>=4docs"] = len(bursts)
out["bursts_explained_by_aa"] = sum(explained(d) for d in bursts)
out["unexplained_bursts"] = [(d.isoformat(), D[d]) for d in bursts if not explained(d)]
# Base rate: mean docs in days +1..+3 after high-aa days vs quiet days.
hi = [d for d in days if aa[d] >= 40]
lo = [d for d in days if aa[d] < 15]
out["mean_docs_next3_after_aa>=40"] = round(sum(win(d, a=1, b=3) for d in hi) / max(len(hi), 1), 2)
out["mean_docs_next3_after_aa<15"] = round(sum(win(d, a=1, b=3) for d in lo) / max(len(lo), 1), 3)
out["n_aa>=40_days"], out["n_aa<15_days"] = len(hi), len(lo)


def ranks(v):
    """Return average ranks of V, ties sharing their mean rank."""
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


# Spearman between daily aa and docs summed over the next 3 days.
x = [aa[d] for d in days]
y = [win(d, a=1, b=3) for d in days]
rx, ry = ranks(x), ranks(y)
n = len(x)
mx, my = sum(rx) / n, sum(ry) / n
cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
vx = sum((a - mx) ** 2 for a in rx)
vy = sum((b - my) ** 2 for b in ry)
out["spearman_aa_vs_docs_next3"] = round(cov / (vx * vy) ** 0.5, 3)
out["top_storms"] = sorted([(d.isoformat(), mx, win(d, a=0, b=4)) for d, mx in storms], key=lambda t: -t[1])[:12]
print(json.dumps(out, indent=1, default=str))
