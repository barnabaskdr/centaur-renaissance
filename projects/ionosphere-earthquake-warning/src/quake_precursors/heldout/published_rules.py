"""Audit of published GIM 'precursor' rules R1-R5 and strict S2-S5 (each also '+q', Kp >= 4 days excluded): how often
each fires before 2023-2025 M7+ quakes and in 20 random control dates per epicentre (full history, over 30 days from
any M7+ within 2000 km, seed 20261020), hourly CODE GIM TEC bilinear at the epicentre; frozen in probe.md.
Arguments: A1 A0 KP EQ OUT   (stacked maps, first day, Kp file, quake CSV, output prefix)"""

import csv
import datetime as dt
import math
import random
import sys
from math import comb

import numpy as np

A1, A0, KP, EQ, OUT = sys.argv[1:6]
arr = np.concatenate([np.load(A0), np.load(A1)])  # (days, 24, 71, 73)
D0 = dt.date(2022, 1, 1) + dt.timedelta(289)  # 2022 day 290
LA1, DLA, LO1, DLO = 87.5, -2.5, -180.0, 5.0
random.seed(20261020)
kp = {}
with open(KP) as fh:
    for ln in fh:
        if ln.startswith("#"):
            continue
        f = ln.split()
        kp[dt.date(int(f[0]), int(f[1]), int(f[2]))] = max(map(float, f[7:15]))


def series(lat, lon):
    """Return the bilinear hourly TEC series at a point, shaped (days, 24)."""
    y, x = (lat - LA1) / DLA, (lon - LO1) / DLO
    y0, x0 = math.floor(y), math.floor(x)
    fy, fx = y - y0, x - x0
    x1 = min(x0 + 1, arr.shape[3] - 1)
    return (
        (1 - fy) * (1 - fx) * arr[:, :, y0, x0]
        + (1 - fy) * fx * arr[:, :, y0, x1]
        + fy * (1 - fx) * arr[:, :, y0 + 1, x0]
        + fy * fx * arr[:, :, y0 + 1, x1]
    ).astype(float)  # (days, 24)


RULES = {
    "R1": (15, "iqr", 1.5, 6, 5),
    "R2": (27, "iqr", 1.5, 1, 27),
    "R3": (15, "sd", 1.4, 1, 30),
    "R4": (15, "neg5", 5.0, 1, 30),
    "R5": (15, "iqr", 1.5, 1, 16),
    "S2": (27, "iqr", 1.5, 6, 27),
    "S3": (15, "sd", 1.4, 6, 30),
    "S4": (15, "neg5", 5.0, 6, 30),
    "S5": (15, "iqr", 1.5, 6, 16),
}
NEED = 30 + 27


def flags(S, i_ref):
    """Per rule and variant: (fired, positive-fired) for the window before day index i_ref; None if data missing."""
    if i_ref - NEED < 0 or np.isnan(S[i_ref - NEED : i_ref]).any():
        return None
    res = {}
    for name, (n, kind, k, minh, win) in RULES.items():
        fired = {"": [False, False, 0], "+q": [False, False, 0]}
        for j in range(1, win + 1):
            i = i_ref - j
            B = S[i - n : i]
            x = S[i]
            if kind == "iqr":
                med = np.median(B, 0)
                q1, q3 = np.percentile(B, [25, 75], 0)
                up, lo = x > med + k * (q3 - q1), x < med - k * (q3 - q1)
            elif kind == "sd":
                m, s = B.mean(0), B.std(0)
                up, lo = x > m + k * s, x < m - k * s
            else:
                med = np.median(B, 0)
                up, lo = np.zeros(24, bool), x < med - k
            pos, neg = up.sum() >= minh, lo.sum() >= minh
            if not (pos or neg):
                continue
            day = D0 + dt.timedelta(i)
            for v in ("", "+q"):
                if (v == "+q" or name in ("R5", "S5")) and kp.get(day, 0) >= 4:
                    continue
                fired[v][0] = True
                fired[v][1] |= bool(pos)
                fired[v][2] += 1
        for v in fired:
            res[name + v] = tuple(fired[v])
    return res


with open(EQ) as fh:
    eqs = [
        (
            dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00")),
            float(r["latitude"]),
            float(r["longitude"]),
            float(r["mag"]),
            r["place"],
        )
        for r in csv.DictReader(fh)
    ]


def gc(a, *, b, c, d):
    """Return the great-circle distance in km between (a, b) and (c, d)."""
    p1, p2, dl = map(math.radians, (a, c, d - b))
    return 6371 * math.acos(max(-1, min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl))))


ndays = arr.shape[0]
keys = None
ev = {}
ct = {}
evd = {}
ctd = {}
rows = []
for t, la, lo, mag, place in eqs:
    if abs(la) > 85:
        continue
    S = series(la, lo)
    i_ref = (t.date() - D0).days
    f = flags(S, i_ref)
    if f is None:
        print("skip (data gap)", t.date(), place)
        continue
    keys = keys or list(f)
    for k in keys:
        ev.setdefault(k, []).append(f[k][0])
        evd.setdefault(k, []).append(f[k][2] / RULES[k[:2]][4])
    near = [(e[0].date() - D0).days for e in eqs if gc(la, b=lo, c=e[1], d=e[2]) <= 2000]
    cands = [i for i in range(NEED, ndays) if all(abs(i - n) > 30 for n in near)]
    site = {k: [] for k in keys}
    for i in random.sample(cands, min(20, len(cands))):
        g = flags(S, i)
        if g is None:
            continue
        for k in keys:
            ct.setdefault(k, []).append(g[k][0])
            site[k].append(g[k][0])
            ctd.setdefault(k, []).append(g[k][2] / RULES[k[:2]][4])
    rows.append(
        {
            "time": t.isoformat(),
            "mag": mag,
            "place": place,
            **{k: int(f[k][0]) for k in keys},
            **{"ctrl_" + k: round(float(np.mean(site[k])), 2) if site[k] else "" for k in keys},
        }
    )
if keys is None:
    raise SystemExit("no event with a full data window")
with open(OUT, "w") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"events {len(ev[keys[0]])}, control windows {len(ct[keys[0]])}")
print("rule   event_rate  control_rate  P(events>=k | control rate)")
for k in keys:
    n, h, p = len(ev[k]), sum(ev[k]), float(np.mean(ct[k]))
    pv = sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(h, n + 1))
    print(
        f"{k:5s}  {h:2d}/{n} ({h / n:.2f})   {p:.3f}         {pv:.3f}   share of window days anomalous: "
        f"events {np.mean(evd[k]):.3f} controls {np.mean(ctd[k]):.3f}"
    )
