"""Split the plain and local R1+q scores by magnitude (M7.5+) and depth (70 km), exploratory only; same events,
controls and seed as local_condition.py, whose totals it must reproduce. Frozen in probe.md before any score.
Arguments: STACK_NPY FIRST_DAY KP_TXT EQ_CSV"""

import csv
import datetime as dt
import random
import sys

import numpy as np

from quake_precursors.heldout.local_condition import LAST, LOOKBACK, REF_OFFSETS, SEED, _fires, _gc, _series, _tail

TESTS = 8  # 2 rules x 4 subsets
SUBSETS = {
    "M7.5+": lambda m, d: m >= 7.5,
    "M<7.5": lambda m, d: m < 7.5,
    "shallow <=70 km": lambda m, d: d <= 70,
    "deep >70 km": lambda m, d: d > 70,
}


def main() -> None:
    """Score both rules within each magnitude and depth subset against that subset's own control windows."""
    arr = np.load(sys.argv[1], mmap_mode="r")
    first = dt.date.fromisoformat(sys.argv[2])
    with open(sys.argv[3]) as f:
        kp = {dt.date(int(x[0]), int(x[1]), int(x[2])): max(map(float, x[7:15]))
              for x in (ln.split() for ln in f if not ln.startswith("#"))}  # fmt: skip
    with open(sys.argv[4]) as f:
        eqs = [(dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00")).date(), float(r["latitude"]),
                float(r["longitude"]), float(r["mag"]), float(r["depth"])) for r in csv.DictReader(f)]  # fmt: skip
    ndays, last_i = arr.shape[0], (LAST - first).days
    quiet = [kp.get(first + dt.timedelta(days=i), 0) < 4 for i in range(ndays)]
    random.seed(SEED)
    rows = []
    for day, lat, lon, mag, depth in eqs:
        i_ref = (day - first).days
        if abs(lat) > 85 or not LOOKBACK <= i_ref <= last_i:
            continue
        epi = _series(arr, lat=lat, lon=lon)
        refs = [_series(arr, lat=lat, lon=lon + o) for o in REF_OFFSETS]
        ok = [not np.isnan(epi[i - LOOKBACK : i]).any() for i in range(ndays)]
        if not ok[i_ref]:
            continue
        ev = _fires(epi, refs=refs, i_ref=i_ref, quiet=quiet)
        near = [(e[0] - first).days for e in eqs if _gc(lat, b=lon, c=e[1], d=e[2]) <= 2000]
        cands = [i for i in range(LOOKBACK, last_i + 1) if ok[i] and all(abs(i - n) > 30 for n in near)]
        ct = [_fires(epi, refs=refs, i_ref=i, quiet=quiet) for i in random.sample(cands, min(20, len(cands)))]
        rows.append((mag, depth, ev, ct))
    print(f"events {len(rows)}, control windows {sum(len(r[3]) for r in rows)}")
    for k, name in enumerate(("plain", "local")):
        hits = sum(r[2][k] for r in rows)
        print(f"all, {name}: {hits}/{len(rows)}, controls {np.mean([c[k] for r in rows for c in r[3]]):.3f}")
    for label, keep in SUBSETS.items():
        sub = [r for r in rows if keep(r[0], r[1])]
        for k, name in enumerate(("plain", "local")):
            hits, n = sum(r[2][k] for r in sub), len(sub)
            rate = float(np.mean([c[k] for r in sub for c in r[3]]))
            p = _tail(hits, n=n, p=rate)
            flag = "  <- hint" if p < 0.01 / TESTS and hits / n - rate >= 0.10 else ""
            print(f"{label}, {name}: {hits}/{n} = {hits / n:.3f}, controls {rate:.3f}, "
                  f"gap {hits / n - rate:+.3f}, P {p:.4g}{flag}")  # fmt: skip


if __name__ == "__main__":
    main()
