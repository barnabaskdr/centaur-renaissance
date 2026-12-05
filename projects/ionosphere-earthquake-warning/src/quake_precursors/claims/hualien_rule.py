"""Feng et al. (2025, Hualien 2024) rule over every held-out M7+ quake: a quiet day in -27..-1 on which TEC at the
epicentre and at its magnetic conjugate point both rise above that window's own median + 1.5 IQR at the same hour.
Seeded random control windows at the same epicentres; rule, readings and line are in probe.md, freeze of 2026-11-20.
Arguments: none   (from the probe folder)"""

import csv
import datetime as dt
import math
import random
import sys
from math import comb
from pathlib import Path

import numpy as np
from apexpy import Apex

from quake_precursors.heldout.heldout_run import _strata

SEED = 20261121
BASE, K, KP_QUIET, CONTROLS, NEAR_KM, NEAR_DAYS, HEIGHT_KM = 27, 1.5, 4.0, 20, 2000, 30, 300
LA1, DLA, LO1, DLO = 87.5, -2.5, -180.0, 5.0
READINGS = {"HC": 0.0, "HC20": 20.0}  # TECU the epicentre must stand above its median in a flagged hour
DECIDING, REPLICATION = "hourly", "held"
P_BAR, GAP_BAR, REP_BAR = 0.01, 0.10, 0.05
CLAIM = (dt.date(2024, 4, 2), 23.81, 121.74)  # the paper's epicentre; 2 April 23:58 UTC, its "3 April" local
DISCOVERY = (Path("data/gim_2023_2025.npy"), dt.date(2023, 1, 1))


def _kp_storm(first: dt.date, *, n: int) -> np.ndarray:
    storm = np.ones(n, bool)
    for line in Path("data/kp_heldout.txt").read_text().splitlines():
        f = line.split()
        if line.startswith("#"):
            continue
        i = (dt.date(int(f[0]), int(f[1]), int(f[2])) - first).days
        if 0 <= i < n:
            storm[i] = max(float(v) for v in f[7:15]) >= KP_QUIET
    return storm


def _series(arr: np.ndarray, *, lat: float, lon: float) -> np.ndarray:
    y, x = (lat - LA1) / DLA, (lon - LO1) / DLO
    y0, x0 = int(math.floor(y)), int(math.floor(x))
    fy, fx = y - y0, x - x0
    x1 = (x0 + 1) % arr.shape[3]
    cells = arr[:, :, y0 : y0 + 2][:, :, :, [x0, x1]].astype(float)
    w = np.array([[(1 - fy) * (1 - fx), (1 - fy) * fx], [fy * (1 - fx), fy * fx]])
    return (cells * w).sum(axis=(2, 3))


def conjugate(lat: float, *, lon: float, year: float) -> tuple[float, float]:
    """Return the geographic point at the mirrored quasi-dipole latitude, at HEIGHT_KM, for the given decimal year."""
    apex = Apex(date=year)
    qlat, qlon = apex.geo2qd(lat, lon, HEIGHT_KM)
    clat, clon, _ = apex.qd2geo(-qlat, qlon, HEIGHT_KM)
    return float(clat), (float(clon) + 180) % 360 - 180


def _fires(epi: np.ndarray, *, conj: np.ndarray, storm: np.ndarray, i_ref: int, over: float) -> bool | None:
    lo = i_ref - BASE
    if lo < 0 or i_ref > len(epi) or np.isnan(epi[lo:i_ref]).any() or np.isnan(conj[lo:i_ref]).any():
        return None
    up = []
    for x in (epi, conj):
        q1, med, q3 = np.nanpercentile(x[lo:i_ref], [25, 50, 75], axis=0)
        up.append((x[lo:i_ref] > med + K * (q3 - q1), med))
    hit = up[0][0] & up[1][0] & (epi[lo:i_ref] - up[0][1] >= over)
    return bool((hit.any(axis=1) & ~storm[lo:i_ref]).any())


def _gc(a: float, *, b: float, c: float, d: float) -> float:
    p1, p2, dl = map(math.radians, (a, c, d - b))
    return 6371 * math.acos(max(-1, min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl))))


def _stratum(name: str) -> dict[str, tuple[list[bool], list[bool]]]:
    s = next(x for x in _strata() if x.name == name)
    arr = np.load(s.stack, mmap_mode="r")
    n = arr.shape[0]
    storm = _kp_storm(first=s.first, n=n)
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
        clat, clon = conjugate(lat=lat, lon=lon, year=day.year + day.timetuple().tm_yday / 366)
        if abs(clat) > 85:
            continue
        epi, conj = _series(arr=arr, lat=lat, lon=lon), _series(arr=arr, lat=clat, lon=clon)
        if _fires(epi=epi, conj=conj, storm=storm, i_ref=i_ref, over=0.0) is None:
            continue
        near = [(e[0] - s.first).days for e in eqs if _gc(lat, b=lon, c=e[1], d=e[2]) <= NEAR_KM]
        cands = [i for i in range(BASE, n) if all(abs(i - m) > NEAR_DAYS for m in near)]
        picks = rng.sample(cands, min(CONTROLS, len(cands)))
        for k, over in READINGS.items():
            res[k][0].append(bool(_fires(epi=epi, conj=conj, storm=storm, i_ref=i_ref, over=over)))
            res[k][1].extend(
                g for i in picks if (g := _fires(epi=epi, conj=conj, storm=storm, i_ref=i, over=over)) is not None
            )
    return res


def _claim() -> None:
    arr = np.load(DISCOVERY[0], mmap_mode="r")
    day, lat, lon = CLAIM
    clat, clon = conjugate(lat=lat, lon=lon, year=2024.25)
    i_ref = (day - DISCOVERY[1]).days
    epi, conj = _series(arr=arr, lat=lat, lon=lon), _series(arr=arr, lat=clat, lon=clon)
    storm = _kp_storm(first=DISCOVERY[1], n=arr.shape[0])
    flags = {k: _fires(epi=epi, conj=conj, storm=storm, i_ref=i_ref, over=over) for k, over in READINGS.items()}
    print(f"Hualien 2024 on our maps, conjugate {clat:.1f}, {clon:.1f}: {flags}")


def _line(ev: list[bool], ct: list[bool]) -> tuple[int, int, float, float]:
    n, h, p = len(ev), sum(ev), sum(ct) / len(ct)
    return h, n, p, sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(h, n + 1))


def main() -> None:
    """Check the paper's own event, then score both readings on both strata and print the frozen line."""
    _claim()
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
    main() if len(sys.argv) == 1 else sys.exit("usage: hualien_rule.py")
