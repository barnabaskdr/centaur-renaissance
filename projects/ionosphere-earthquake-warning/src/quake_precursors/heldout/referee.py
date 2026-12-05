"""Post-hoc checks the 2026-11-29 cold read asked for, none preregistered. R1+q (local_condition.py's plain rule) per
stratum with controls drawn as registered and with controls matched on season, F10.7 and quiet days; events with no
other M7+ within 2,000 km and 30 days; shallow events; 95% upper bounds from a bootstrap over epicentres.
Arguments: STACK_NPY FIRST_DAY LAST_DAY KP_TXT EQ_CSV   (from the probe folder; EQ_CSV carries depth)"""

import csv
import datetime as dt
import random
import sys

import numpy as np

from quake_precursors.heldout.local_condition import LOOKBACK, SEED, WINDOW, _fires, _gc, _series, _tail

DOY, F107_TOL, F107_DAYS = 30, 0.15, 27  # matched controls: within 30 days of year, F10.7 within 15% over 27 days
NEAR_KM, NEAR_DAYS, SHALLOW_KM = 2000, 30, 70
DRAWS, BOOT = 20, 5000


def _bound(rows: list[tuple[bool, float]]) -> tuple[float, float, float, float]:
    ev = np.array([r[0] for r in rows], float)
    ct = np.array([r[1] for r in rows])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ev), (BOOT, len(ev)))
    gaps = ev[idx].mean(1) - ct[idx].mean(1)
    rate = float(ct.mean())
    return ev.mean() - rate, _tail(int(ev.sum()), n=len(ev), p=rate), rate, float(np.percentile(gaps, 95))


def main() -> None:
    """Print each design's events firing, control rate, one-sided P and bootstrap 95% upper bound on the gap."""
    arr = np.load(sys.argv[1], mmap_mode="r")
    first, last = dt.date.fromisoformat(sys.argv[2]), dt.date.fromisoformat(sys.argv[3])
    kp, f107 = {}, {}
    with open(sys.argv[4]) as f:
        for x in (ln.split() for ln in f if not ln.startswith("#")):
            day = dt.date(int(x[0]), int(x[1]), int(x[2]))
            kp[day] = max(map(float, x[7:15]))
            f107[day] = float(x[25]) if float(x[25]) > 0 else np.nan
    with open(sys.argv[5]) as f:
        eqs = [(dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00")).date(), float(r["latitude"]),
                float(r["longitude"]), float(r["depth"])) for r in csv.DictReader(f)]  # fmt: skip
    ndays, last_i = arr.shape[0], (last - first).days
    days = [first + dt.timedelta(days=i) for i in range(ndays)]
    quiet = [kp.get(d, 0) < 4 for d in days]
    flux = np.array([f107.get(d, np.nan) for d in days])
    mean_f = [np.nanmean(flux[max(0, i - F107_DAYS) : i]) if i else np.nan for i in range(ndays)]
    nquiet = [sum(quiet[i - j] for j in range(1, WINDOW + 1)) if i > WINDOW else -1 for i in range(ndays)]
    random.seed(SEED)
    rows = []
    for day, lat, lon, depth in eqs:
        i_ref = (day - first).days
        if abs(lat) > 85 or not LOOKBACK <= i_ref <= last_i:
            continue
        epi = _series(arr, lat=lat, lon=lon)
        ok = [i >= LOOKBACK and not np.isnan(epi[i - LOOKBACK : i]).any() for i in range(ndays)]
        if not ok[i_ref]:
            continue
        near = [e[0] for e in eqs if _gc(lat, b=lon, c=e[1], d=e[2]) <= NEAR_KM]
        alone = all(e == day or abs((e - day).days) > NEAR_DAYS for e in near)
        near_i = [(e - first).days for e in near]
        cands = [i for i in range(LOOKBACK, last_i + 1) if ok[i] and all(abs(i - n) > NEAR_DAYS for n in near_i)]
        doy = lambda i: min(  # noqa: E731 - local
            abs(days[i].timetuple().tm_yday - day.timetuple().tm_yday),  # noqa: B023 - used in this iteration only
            365 - abs(days[i].timetuple().tm_yday - day.timetuple().tm_yday),  # noqa: B023 - same
        )
        f0 = mean_f[i_ref]
        matched = [i for i in cands if doy(i) <= DOY and nquiet[i] == nquiet[i_ref]
                   and abs(mean_f[i] - f0) <= F107_TOL * f0]  # fmt: skip
        fire = _fires(epi, refs=[], i_ref=i_ref, quiet=quiet)[0]
        reg = [_fires(epi, refs=[], i_ref=i, quiet=quiet)[0] for i in random.sample(cands, min(DRAWS, len(cands)))]
        mat = [_fires(epi, refs=[], i_ref=i, quiet=quiet)[0] for i in random.sample(matched, min(DRAWS, len(matched)))]
        rows.append((fire, float(np.mean(reg)), float(np.mean(mat)) if mat else np.nan, alone, depth, len(matched)))
    n_thin = sum(r[5] < 5 for r in rows)
    print(f"stratum {first}..{last}: events {len(rows)}; events with under 5 matched candidates {n_thin}")
    print(f"median matched candidates {np.median([r[5] for r in rows]):.0f}")
    designs = {
        "registered controls, all events": [(r[0], r[1]) for r in rows],
        "matched controls, all events": [(r[0], r[2]) for r in rows if r[5] >= 5],
        "registered controls, no M7+ within 2,000 km and 30 days": [(r[0], r[1]) for r in rows if r[3]],
        "matched controls, no M7+ within 2,000 km and 30 days": [(r[0], r[2]) for r in rows if r[3] and r[5] >= 5],
        "matched controls, depth <= 70 km": [(r[0], r[2]) for r in rows if r[4] <= SHALLOW_KM and r[5] >= 5],
        "matched controls, shallow and alone": [
            (r[0], r[2]) for r in rows if r[4] <= SHALLOW_KM and r[3] and r[5] >= 5
        ],
    }
    for name, sub in designs.items():
        gap, p, rate, hi = _bound(sub)
        hits = sum(s[0] for s in sub)
        print(f"{name}: {hits}/{len(sub)} = {hits / len(sub):.3f}, controls {rate:.3f}, gap {gap:+.3f}, "
              f"P {p:.3g}, 95% upper bound {hi:+.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
