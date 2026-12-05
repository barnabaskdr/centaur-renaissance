"""Add the unencoded spatial condition to R1+q: an anomaly hour counts only if it is local to the epicentre, not shared
along its latitude. Hourly held-out stratum, controls drawn as the registered run draws them; frozen in probe.md before
any score.
Arguments: STACK_NPY FIRST_DAY KP_TXT EQ_CSV"""

import csv
import datetime as dt
import math
import random
import sys
from math import comb

import numpy as np

SEED = 19982026
LOOKBACK, WINDOW, BASE, MINH, K = 57, 5, 15, 6, 1.5  # R1: 15-day median +- 1.5 IQR, 6 hours, days -5..-1
REF_OFFSETS = (60.0, 120.0, 180.0, 240.0, 300.0)  # reference longitudes on the epicentre's latitude
MAX_SHARED = 1  # an hour is local if at most this many references share its sign
LAST = dt.date(2022, 12, 31)
LA1, DLA, LO1, DLO = 87.5, -2.5, -180.0, 5.0


def _series(arr: np.ndarray, *, lat: float, lon: float) -> np.ndarray:
    lon = (lon + 180.0) % 360.0 - 180.0
    y, x = (lat - LA1) / DLA, (lon - LO1) / DLO
    y0, x0 = math.floor(y), math.floor(x)
    fy, fx = y - y0, x - x0
    x1 = min(x0 + 1, arr.shape[3] - 1)
    return ((1 - fy) * (1 - fx) * arr[:, :, y0, x0] + (1 - fy) * fx * arr[:, :, y0, x1]
            + fy * (1 - fx) * arr[:, :, y0 + 1, x0] + fy * fx * arr[:, :, y0 + 1, x1]).astype(float)  # fmt: skip


def _signs(s: np.ndarray, *, i: int) -> np.ndarray:
    b = s[i - BASE : i]
    med = np.median(b, 0)
    q1, q3 = np.percentile(b, [25, 75], 0)
    return (s[i] > med + K * (q3 - q1)).astype(int) - (s[i] < med - K * (q3 - q1)).astype(int)


def _fires(epi: np.ndarray, *, refs: list[np.ndarray], i_ref: int, quiet: list[bool]) -> tuple[bool, bool]:
    plain = local = False
    for j in range(1, WINDOW + 1):
        i = i_ref - j
        if not quiet[i]:
            continue
        e = _signs(epi, i=i)
        shared = sum((_signs(r, i=i) == e) & (e != 0) for r in refs)
        for sign in (1, -1):
            plain |= int((e == sign).sum()) >= MINH
            local |= int(((e == sign) & (shared <= MAX_SHARED)).sum()) >= MINH
    return plain, local


def _gc(a: float, *, b: float, c: float, d: float) -> float:
    p1, p2, dl = map(math.radians, (a, c, d - b))
    cos = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return 6371 * math.acos(max(-1.0, min(1.0, cos)))


def _tail(hits: int, *, n: int, p: float) -> float:
    return sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(hits, n + 1))


def main() -> None:
    """Score plain R1+q and its local version before each hourly-stratum M7+ event and in random windows."""
    arr = np.load(sys.argv[1], mmap_mode="r")
    first = dt.date.fromisoformat(sys.argv[2])
    with open(sys.argv[3]) as f:
        kp = {dt.date(int(x[0]), int(x[1]), int(x[2])): max(map(float, x[7:15]))
              for x in (ln.split() for ln in f if not ln.startswith("#"))}  # fmt: skip
    with open(sys.argv[4]) as f:
        eqs = [(dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00")).date(), float(r["latitude"]),
                float(r["longitude"]), r["place"]) for r in csv.DictReader(f)]  # fmt: skip
    ndays, last_i = arr.shape[0], (LAST - first).days
    quiet = [kp.get(first + dt.timedelta(days=i), 0) < 4 for i in range(ndays)]
    random.seed(SEED)
    ev = {"plain": [], "local": []}
    ct = {"plain": [], "local": []}
    for day, lat, lon, place in eqs:
        i_ref = (day - first).days
        if abs(lat) > 85 or not LOOKBACK <= i_ref <= last_i:
            continue
        epi = _series(arr, lat=lat, lon=lon)
        refs = [_series(arr, lat=lat, lon=lon + o) for o in REF_OFFSETS]
        ok = [not np.isnan(epi[i - LOOKBACK : i]).any() for i in range(ndays)]
        if not ok[i_ref]:
            print(f"skip (gap) {day} {place}")
            continue
        p, loc = _fires(epi, refs=refs, i_ref=i_ref, quiet=quiet)
        ev["plain"].append(p)
        ev["local"].append(loc)
        near = [(e[0] - first).days for e in eqs if _gc(lat, b=lon, c=e[1], d=e[2]) <= 2000]
        cands = [i for i in range(LOOKBACK, last_i + 1) if ok[i] and all(abs(i - n) > 30 for n in near)]
        for i in random.sample(cands, min(20, len(cands))):
            p, loc = _fires(epi, refs=refs, i_ref=i, quiet=quiet)
            ct["plain"].append(p)
            ct["local"].append(loc)
    print(f"events {len(ev['plain'])}, control windows {len(ct['plain'])}, first map {first}")
    out = {}
    for name in ("plain", "local"):
        hits, n, rate = sum(ev[name]), len(ev[name]), float(np.mean(ct[name]))
        out[name] = (hits / n - rate, _tail(hits, n=n, p=rate), rate)
        print(f"R1+q {name}: {hits}/{n} = {hits / n:.3f}, controls {rate:.3f}, gap {hits / n - rate:+.3f}, "
              f"P {out[name][1]:.4g}")  # fmt: skip
    gap, p, rate = out["local"]
    print("VERDICT LINE: " + ("local claim survives" if p < 0.01 and gap >= 0.10 else "null for the local rule"))
    print(f"local random-window firing {'below' if rate < 0.30 else 'not below'} 0.30")


if __name__ == "__main__":
    main()
