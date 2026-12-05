"""Li et al. (2026, Mexico 2022) rule over every held-out M7+ quake: a day in -30..-1 whose epicentre TEC leaves the
27-day sliding median +-1.5 IQR band while SSN, F10.7, Dst and Hp30 stay inside their own bands. Seeded random
control windows at the same epicentres; rule, readings and line are in probe.md, freeze of 2026-11-20.
Arguments: none   (from the probe folder)"""

import csv
import datetime as dt
import math
import random
import sys
from math import comb
from pathlib import Path

import numpy as np

from quake_precursors.heldout.heldout_run import _strata

SEED = 20261120
WINDOW, BASE, K, CONTROLS, NEAR_KM, NEAR_DAYS = 30, 27, 1.5, 20, 2000, 30
LA1, DLA, LO1, DLO = 87.5, -2.5, -180.0, 5.0
READINGS = {"MX": 1, "MX6": 6}
DECIDING, REPLICATION = "hourly", "held"
P_BAR, GAP_BAR, REP_BAR = 0.01, 0.10, 0.05
CLAIM = (dt.date(2022, 9, 19), 18.37, -103.08)  # USGS epicentre of the Mw 7.6 Michoacán quake


def _band_out(x: np.ndarray, *, i: int) -> np.ndarray:
    b = x[i - BASE : i]
    q1, med, q3 = np.nanpercentile(b, [25, 50, 75], axis=0)
    return (x[i] > med + K * (q3 - q1)) | (x[i] < med - K * (q3 - q1))


def _indices(first: dt.date, *, n: int) -> np.ndarray:
    days = [first + dt.timedelta(days=i) for i in range(n)]
    pos = {d: i for i, d in enumerate(days)}
    daily = np.full((n, 2), np.nan)
    for line in Path("data/kp_heldout.txt").read_text().splitlines():
        f = line.split()
        if line.startswith("#") or (d := dt.date(int(f[0]), int(f[1]), int(f[2]))) not in pos:
            continue
        daily[pos[d]] = [float(f[24]), float(f[25])]
    daily[daily < 0] = np.nan
    dst = np.full((n, 24), np.nan)
    for y in range(first.year, days[-1].year + 1):
        for line in Path(f"data/omni/omni2_{y}.dat").read_text().splitlines():
            f = line.split()
            d = dt.date(int(f[0]), 1, 1) + dt.timedelta(days=int(f[1]) - 1)
            if d in pos and float(f[40]) != 99999:
                dst[pos[d], int(f[2])] = float(f[40])
    hp = np.full((n, 48), np.nan)
    for line in Path("data/hp30.txt").read_text().splitlines():
        f = line.split()
        if line.startswith("#") or (d := dt.date(int(f[0]), int(f[1]), int(f[2]))) not in pos:
            continue
        if float(f[7]) >= 0:
            hp[pos[d], int(float(f[3]) * 2)] = float(f[7])
    out = np.zeros(n, bool)
    for i in range(BASE, n):
        out[i] = any(_band_out(x=x, i=i).any() for x in (daily, dst, hp))
    return out


def _series(arr: np.ndarray, *, lat: float, lon: float) -> np.ndarray:
    y, x = (lat - LA1) / DLA, (lon - LO1) / DLO
    y0, x0 = int(math.floor(y)), int(math.floor(x))
    fy, fx = y - y0, x - x0
    x1 = (x0 + 1) % arr.shape[3]
    cells = arr[:, :, y0 : y0 + 2][:, :, :, [x0, x1]].astype(float)
    w = np.array([[(1 - fy) * (1 - fx), (1 - fy) * fx], [fy * (1 - fx), fy * fx]])
    return (cells * w).sum(axis=(2, 3))


def _fires(tec: np.ndarray, *, disturbed: np.ndarray, i_ref: int, need: int) -> bool | None:
    if i_ref - WINDOW - BASE < 0 or i_ref > len(tec) or np.isnan(tec[i_ref - WINDOW - BASE : i_ref]).any():
        return None
    for i in range(i_ref - WINDOW, i_ref):
        if not disturbed[i] and _band_out(x=tec, i=i).sum() >= need:
            return True
    return False


def _gc(a: float, *, b: float, c: float, d: float) -> float:
    p1, p2, dl = map(math.radians, (a, c, d - b))
    return 6371 * math.acos(max(-1, min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl))))


def _stratum(name: str) -> dict[str, tuple[list[bool], list[bool]]]:
    s = next(x for x in _strata() if x.name == name)
    arr = np.load(s.stack, mmap_mode="r")
    n = arr.shape[0]
    disturbed = _indices(first=s.first, n=n)
    with Path("data/usgs_m7_heldout.csv").open() as f:
        eqs = [
            (dt.date.fromisoformat(r["time"][:10]), float(r["latitude"]), float(r["longitude"]))
            for r in csv.DictReader(f)
        ]
    rng = random.Random(SEED)
    res = {k: ([], []) for k in READINGS}
    for day, lat, lon in eqs:
        i_ref = (day - s.first).days
        if not s.first <= day <= s.last_map or abs(lat) > 85:
            continue
        tec = _series(arr=arr, lat=lat, lon=lon)
        if _fires(tec=tec, disturbed=disturbed, i_ref=i_ref, need=1) is None:
            continue
        near = [(e[0] - s.first).days for e in eqs if _gc(lat, b=lon, c=e[1], d=e[2]) <= NEAR_KM]
        cands = [i for i in range(WINDOW + BASE, n) if all(abs(i - m) > NEAR_DAYS for m in near)]
        picks = rng.sample(cands, min(CONTROLS, len(cands)))
        for k, need in READINGS.items():
            res[k][0].append(bool(_fires(tec=tec, disturbed=disturbed, i_ref=i_ref, need=need)))
            res[k][1].extend(
                g for i in picks if (g := _fires(tec=tec, disturbed=disturbed, i_ref=i, need=need)) is not None
            )
    if name == DECIDING:
        i_claim = (CLAIM[0] - s.first).days - 10
        out = _band_out(x=_series(arr=arr, lat=CLAIM[1], lon=CLAIM[2]), i=i_claim)
        print(
            f"Mexico 2022 day -10: TEC hours out of band {int(out.sum())}, indices disturbed {bool(disturbed[i_claim])}"
        )
    return res


def _line(ev: list[bool], ct: list[bool]) -> tuple[int, int, float, float]:
    n, h, p = len(ev), sum(ev), sum(ct) / len(ct)
    return h, n, p, sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(h, n + 1))


def main() -> None:
    """Score both readings on both strata and print the frozen line."""
    lines = {name: {k: _line(*v) for k, v in _stratum(name).items()} for name in (DECIDING, REPLICATION)}
    ranked = sorted(READINGS, key=lambda k: lines[DECIDING][k][3])
    alive = True
    for i, k in enumerate(ranked):
        h, n, p, pv = lines[DECIDING][k]
        rh, rn, rp, rpv = lines[REPLICATION][k]
        alive = alive and pv < P_BAR / (len(ranked) - i)
        passes = alive and h / n - p >= GAP_BAR and rpv < REP_BAR and rh / rn > rp
        print(f"{k}: hourly {h}/{n} vs {p:.3f} P {pv:.4f} Holm {alive}; 2-hourly {rh}/{rn} vs {rp:.3f} P {rpv:.4f}"
              f"{' PASS' if passes else ''}")  # fmt: skip


if __name__ == "__main__":
    main() if len(sys.argv) == 1 else sys.exit("usage: mexico_rule.py")
