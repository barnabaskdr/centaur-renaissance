"""The Noto paper's station rule on USUD's own GNSS TEC: a 5-minute bin is anomalous when vTEC sits at least 3 TECU
below the 15-day mean minus 1.34 sd of that bin, on a quiet day (Kp < 5, Dst > -50 nT, F10.7 < 150). It is scored for
days -30..-1 before Noto and before 20 random dates, and as a share of all scored days; the call is in probe.md.
Arguments: SERIES_NPZ GFZ_KP_TXT DST_DIR CATALOGUE_CSV..."""

import csv
import datetime as dt
import math
import pathlib
import random
import sys
import warnings

import numpy as np

STATION = (36.133, 138.362)  # USUD, lat and lon as the paper's station table gives them
NOTO = dt.date(2024, 1, 1)
CLAIMED = (dt.date(2023, 12, 7), dt.date(2023, 12, 8))
BASE_DAYS, K_SD, PNA_MIN = 15, 1.34, 3.0
WINDOW = 30
MIN_BASE = 10  # baseline values a bin needs, of 15
MIN_FILL = 0.9  # share of a day's bins with vTEC for the day to be scored
MIN_QUIET = 5  # quiet scored days a window needs to be scorable
HOUR_BINS = 12  # the persistence sensitivity: 12 consecutive anomalous bins, one hour
N_CONTROLS, SEED = 20, 20261115
EXCLUDE_KM, EXCLUDE_DAYS, MIN_MAG = 2000.0, 30, 7.0
CONTROL_SPAN = (dt.date(2023, 1, 11), dt.date(2024, 12, 31))  # 45 days of series before the first window opens


def _km(a: tuple[float, float], *, b: tuple[float, float]) -> float:
    p1, p2, dl = math.radians(a[0]), math.radians(b[0]), math.radians(b[1] - a[1])
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return 6371.0 * math.acos(max(-1.0, min(1.0, c)))


# GFZ Kp file: 'YYYY MM DD days days_m Bsr dB Kp1..Kp8 ap1..ap8 Ap SN F10.7obs F10.7adj D', '#' comments.
def _kp_f107(path: str) -> dict[dt.date, tuple[float, float]]:
    out = {}
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("#"):
                continue
            f = ln.split()
            out[dt.date(int(f[0]), int(f[1]), int(f[2]))] = (max(map(float, f[7:15])), float(f[25]))
    return out


# Kyoto WDC format: 'DSTyymm*dd' then 24 hourly values of 4 columns from column 20, 9999 missing.
def _dst(folder: str) -> dict[dt.date, float]:
    out = {}
    for p in sorted(pathlib.Path(folder).glob("dst*.txt")):
        with open(p) as fh:
            for ln in fh:
                if not ln.startswith("DST"):
                    continue
                day = dt.date(2000 + int(ln[3:5]), int(ln[5:7]), int(ln[8:10]))
                v = [int(ln[20 + 4 * i : 24 + 4 * i]) for i in range(24)]
                out[day] = min(x for x in v if x != 9999)
    return out


def _quakes(paths: list[str]) -> list[dt.date]:
    out = set()
    for p in paths:
        with open(p) as fh:
            for r in csv.DictReader(fh):
                if (
                    float(r["mag"]) >= MIN_MAG
                    and _km(STATION, b=(float(r["latitude"]), float(r["longitude"]))) <= EXCLUDE_KM
                ):
                    out.add(dt.date.fromisoformat(r["time"][:10]))
    return sorted(out)


# Per scored day: largest PNA and whether the day fires (any bin, and one sustained hour), under a baseline mode.
def _days(days: list[dt.date], *, v: np.ndarray, quiet: dict[dt.date, bool], centred: bool) -> dict[dt.date, tuple]:
    idx = {d: i for i, d in enumerate(days)}
    out = {}
    for d, i in idx.items():
        if centred:  # 7 days either side, the day itself left out
            rows = [idx[d + dt.timedelta(days=k)] for k in range(-7, 8) if k and d + dt.timedelta(days=k) in idx]
        else:
            rows = [idx[d - dt.timedelta(days=k)] for k in range(1, BASE_DAYS + 1) if d - dt.timedelta(days=k) in idx]
        if len(rows) < (14 if centred else BASE_DAYS) or np.isfinite(v[i]).mean() < MIN_FILL:
            continue
        base = v[rows]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ok = np.isfinite(base).sum(axis=0) >= MIN_BASE
            pna = np.where(ok, np.nanmean(base, axis=0) - K_SD * np.nanstd(base, axis=0) - v[i], np.nan)
        hit = np.nan_to_num(pna, nan=-1) >= PNA_MIN
        run = max((len(s) for s in "".join("1" if h else "0" for h in hit).split("0")), default=0)
        q = quiet.get(d, False)
        out[d] = (float(np.nanmax(pna)), q and bool(hit.any()), q and run >= HOUR_BINS, q)
    return out


def _window(scored: dict[dt.date, tuple], *, ref: dt.date, col: int) -> bool | None:
    win = [ref - dt.timedelta(days=k) for k in range(1, WINDOW + 1)]
    have = [scored[d] for d in win if d in scored and scored[d][3]]
    if len(have) < MIN_QUIET:
        return None
    return any(s[col] for s in have)


def main() -> None:
    """Print the claimed days, the Noto window, the control windows and the day-level base rate, per reading."""
    z = np.load(sys.argv[1])
    days, v = [dt.date.fromisoformat(s) for s in z["days"]], z["vtec"]
    kp, dst = _kp_f107(sys.argv[2]), _dst(sys.argv[3])
    quiet = {d: d in kp and d in dst and kp[d][0] < 5 and dst[d] > -50 and kp[d][1] < 150 for d in days}
    quakes = _quakes(sys.argv[4:])
    span = [CONTROL_SPAN[0] + dt.timedelta(days=k) for k in range((CONTROL_SPAN[1] - CONTROL_SPAN[0]).days + 1)]
    pool = [d for d in span if all(abs((d - q).days) > EXCLUDE_DAYS for q in quakes)]
    random.Random(SEED).shuffle(pool)
    near = [str(q) for q in quakes if q.year >= 2022]
    print(f"{len(days)} series days, {sum(quiet.values())} quiet; M7+ within {EXCLUDE_KM:.0f} km since 2022: {near}")
    for label, centred in (("trailing 15-day baseline (decides)", False), ("centred 15-day baseline", True)):
        scored = _days(days, v=v, quiet=quiet, centred=centred)
        print(f"\n== {label}: {len(scored)} scored days, {sum(s[3] for s in scored.values())} quiet")
        for d in CLAIMED:
            s = scored.get(d)
            got = f"max PNA {s[0]:.2f} TECU, quiet {s[3]}, fires {s[1]}, fires 1 h {s[2]}" if s else "unscored"
            print(f"  {d}: {got}")
        for col, name in ((1, "any bin"), (2, "one sustained hour")):
            noto = _window(scored, ref=NOTO, col=col)
            got, drawn = [], 0
            for c in pool:  # the first N_CONTROLS scorable dates of one seeded shuffle
                if len(got) == N_CONTROLS:
                    break
                drawn += 1
                w = _window(scored, ref=c, col=col)
                if w is not None:
                    got.append(w)
            rate = sum(got) / len(got) if got else float("nan")
            fired = [s for s in scored.values() if s[3]]
            day_rate = sum(s[col] for s in fired) / len(fired) if fired else float("nan")
            print(f"  {name}: Noto window fires {noto}; controls {sum(got)} of {len(got)} ({rate:.3f}), "
                  f"{drawn - len(got)} drawn unscorable; quiet days firing {day_rate:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
