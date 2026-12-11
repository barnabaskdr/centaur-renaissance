"""The Kahramanmaraş DROT rule (Karatay et al. 2026, 10.17482/uumfd.1660580) at one open IGS station: daily DROT % from
2.5-minute rate of TEC, scored for days -3..-1 before the 2023-02-06 quakes and before 20 random dates; call: probe.md.
TEC as station_tec.py; ROT is the mean over satellites of each one's within-arc slant change mapped to vertical.
Arguments: DATA_DIR STATION LAT LON CATALOGUE_CSV..."""

import csv
import datetime as dt
import math
import pathlib
import random
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from quake_precursors.station import station_tec as i_station_tec
from quake_precursors.station.station_tec import (
    ELEV_MIN,
    GAP_S,
    H_SHELL,
    LAM1,
    LAM2,
    MIN_ARC,
    R_E,
    SLIP_M,
    K,
    _elev,
    _obs,
    _sp3,
)

STEP = 150  # s, the paper's sampling
N_BINS = 86400 // STEP
SHORT, LONG = 5, 101  # median windows in samples: 12.5 min, and 4.2 h rounded to an odd count
MIN_FILL = 0.9  # the paper drops stations under 90% completeness; applied here per day
DROT_MID, DROT_BIG = 50.0, 70.0
QUAKE = dt.date(2023, 2, 6)
WINDOW = (1, 2, 3)  # days before: the paper's 48-72 hours, and HAT2's third day
N_CONTROLS, SEED = 20, 20261115
EXCLUDE_KM, EXCLUDE_DAYS, MIN_MAG = 2000.0, 30, 7.0


def _km(a: tuple[float, float], *, b: tuple[float, float]) -> float:
    p1, p2, dl = math.radians(a[0]), math.radians(b[0]), math.radians(b[1] - a[1])
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return 6371.0 * math.acos(max(-1.0, min(1.0, c)))


def _medfilt(x: np.ndarray, *, n: int) -> np.ndarray:
    pad = np.concatenate([np.full(n // 2, np.nan), x, np.full(n // 2, np.nan)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(sliding_window_view(pad, n), axis=1)


def day_drot(args: tuple[pathlib.Path, str]) -> float:
    """Return one day's DROT %, NaN when the day cannot be scored."""
    data, day = args
    try:
        try:
            rx, obs = _obs(data / f"{day}.crx.gz")
        except ValueError:  # no C1W: the code only sets each arc's constant offset, which ROT cancels
            vars(i_station_tec)["CODES"] = ("C1C", "C2W", "L1C", "L2W")
            rx, obs = _obs(data / f"{day}.crx.gz")
        _, orb = _sp3(data / f"{day}.orb.sp3.gz")
    except (OSError, ValueError, EOFError) as e:
        print(f"skip {day}: {e}", file=sys.stderr)
        return float("nan")
    rot_sum, rot_n = np.zeros(N_BINS), np.zeros(N_BINS)
    for prn, a in obs.items():
        if prn not in orb:
            continue
        a = a[np.all(np.isfinite(a[:, 1:]), axis=1)]
        if len(a) < MIN_ARC:
            continue
        t, p4, l4 = a[:, 0], a[:, 2] - a[:, 1], LAM1 * a[:, 3] - LAM2 * a[:, 4]
        o = orb[prn]
        el = _elev(rx, sv=np.column_stack([np.interp(t, o[:, 0], o[:, j]) for j in (1, 2, 3)]))
        brk = np.flatnonzero((np.diff(t) > GAP_S) | (np.abs(np.diff(l4)) > SLIP_M)) + 1
        for seg in np.split(np.arange(len(t)), brk):
            if len(seg) < MIN_ARC:
                continue
            w = np.sin(np.radians(el[seg])) ** 2
            stec = (l4[seg] + np.average(p4[seg] - l4[seg], weights=w)) / K  # code biases are constant per arc
            z = np.radians(90 - el[seg])
            cosz = np.cos(np.arcsin(R_E / (R_E + H_SHELL) * np.sin(z)))
            sel = el[seg] >= ELEV_MIN
            b = (t[seg][sel] // STEP).astype(int)
            s, m, n = np.zeros(N_BINS), np.zeros(N_BINS), np.zeros(N_BINS)
            np.add.at(s, b, stec[sel])
            np.add.at(m, b, cosz[sel])
            np.add.at(n, b, 1)
            with np.errstate(invalid="ignore"):
                v, f = s / n, m / n
            rot = np.diff(v) * (f[1:] + f[:-1]) / 2 / STEP  # slant change mapped to vertical; NaN unless both bins
            ok = np.isfinite(rot)
            rot_sum[:-1][ok] += rot[ok]
            rot_n[:-1][ok] += 1
    with np.errstate(invalid="ignore"):
        rot = rot_sum / rot_n
    if np.isfinite(rot).mean() < MIN_FILL:
        return float("nan")
    y = _medfilt(rot, n=SHORT)
    d = y - _medfilt(y, n=LONG)
    ok = np.isfinite(d) & np.isfinite(y)
    return float(np.sqrt((d[ok] ** 2).sum()) / np.sqrt((y[ok] ** 2).sum()) * 100)


def main() -> None:
    """Print daily DROT around the quakes, the event window, the control windows and the station's day-level rates."""
    data, station = pathlib.Path(sys.argv[1]), sys.argv[2]
    here = (float(sys.argv[3]), float(sys.argv[4]))
    days = sorted(p.name[:10] for p in data.glob("*.crx.gz"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        vals = list(pool.map(day_drot, [(data, d) for d in days], chunksize=4))
    drot = {dt.date.fromisoformat(d): v for d, v in zip(days, vals, strict=True) if math.isfinite(v)}
    quakes = set()
    for p in sys.argv[5:]:
        with open(p) as fh:
            for r in csv.DictReader(fh):
                if (
                    float(r["mag"]) >= MIN_MAG
                    and _km(here, b=(float(r["latitude"]), float(r["longitude"]))) <= EXCLUDE_KM
                ):
                    quakes.add(dt.date.fromisoformat(r["time"][:10]))
    arr = np.array(list(drot.values()))
    print(f"{station}: {len(days)} days held, {len(drot)} scored; daily DROT median {np.median(arr):.1f}%, "
          f"5th-95th percentile {np.percentile(arr, 5):.1f}-{np.percentile(arr, 95):.1f}%")  # fmt: skip
    print(f"days at or over {DROT_MID:.0f}%: {(arr >= DROT_MID).mean():.3f}; over {DROT_BIG:.0f}%: "
          f"{(arr >= DROT_BIG).mean():.3f}")  # fmt: skip
    for k in range(-5, 1):
        d = QUAKE + dt.timedelta(days=k)
        print(f"  {d} (day {k}): " + (f"{drot[d]:.1f}%" if d in drot else "unscored"))
    first, last = min(drot) + dt.timedelta(days=3), max(drot)
    pool = [first + dt.timedelta(days=k) for k in range((last - first).days + 1)]
    pool = [d for d in pool if all(abs((d - q).days) > EXCLUDE_DAYS for q in quakes)]
    random.Random(SEED).shuffle(pool)
    for line in (DROT_MID, DROT_BIG):

        def fires(ref: dt.date, line: float = line) -> bool | None:
            win = [ref - dt.timedelta(days=k) for k in WINDOW]
            return None if any(d not in drot for d in win) else any(drot[d] >= line for d in win)

        got = [w for w in map(fires, pool) if w is not None][:N_CONTROLS]
        print(f"line {line:.0f}%: quake window fires {fires(QUAKE)}; controls {sum(got)} of {len(got)} "
              f"({sum(got) / len(got):.3f})")  # fmt: skip


if __name__ == "__main__":
    main()
