"""Does Noto's depletion sit nearer the epicentre than at random? Both frozen station rules, run unedited as in
multi_station_rules.py, at every open Japanese IGS station, then the distance-depth statistic for the Noto window
against matched random dates; the call is in probe.md. `series` writes one station's day values, `test` reads them all.
Arguments: series DATA_DIR STATION OUT_NPZ | test OUT_DIR KP DST CSV..."""

import csv
import datetime as dt
import pathlib
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import hatanaka
import numpy as np

from quake_precursors.station.drot_rule import WINDOW as DROT_WINDOW
from quake_precursors.station.drot_rule import day_drot
from quake_precursors.station.multi_station_rules import _gps_types, _has_bias, _vtec
from quake_precursors.station.noto_station_rule import (
    EXCLUDE_DAYS,
    EXCLUDE_KM,
    MIN_MAG,
    MIN_QUIET,
    N_CONTROLS,
    SEED,
    WINDOW,
    _days,
    _dst,
    _km,
    _kp_f107,
)

EPICENTRE = (37.498, 137.242)  # USGS us6000lvw2, the 2024-01-01 M7.5 Noto event
NOTO = dt.date(2024, 1, 1)
MIN_STATIONS = 8  # of the 11 in the statistic, for a date's correlation to be computed
DUPLICATE = ("MSSA",)  # about a kilometre from USUD, so reported but not a second point on the distance ladder
DROT_MID = 50.0  # the Kahramanmaras line, as drot_rule.py freezes it


# A station's geodetic latitude and longitude from its RINEX APPROX POSITION XYZ, on the WGS 84 ellipsoid.
def _header_pos(path: pathlib.Path) -> tuple[float, float]:
    text = hatanaka.decompress(path.read_bytes()).decode("ascii", "replace")
    line = next(ln for ln in text.splitlines() if ln[60:].startswith("APPROX POSITION XYZ"))
    x, y, z = (float(line[14 * i : 14 * (i + 1)]) for i in range(3))
    a, e2 = 6378137.0, 6.69437999014e-3
    lon = np.degrees(np.arctan2(y, x))
    p = np.hypot(x, y)
    lat = np.arctan2(z, p)
    for _ in range(8):
        n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + n * e2 * np.sin(lat), p)
    return float(np.degrees(lat)), float(lon)


def _series(data: pathlib.Path, *, station: str, out: pathlib.Path) -> None:
    days = sorted(p.name[:10] for p in data.glob("*.crx.gz"))
    codes = ("C1W", "C2W", "L1C", "L2W")
    mid = data / f"{days[len(days) // 2]}.crx.gz"
    if "C1W" not in _gps_types(mid):
        codes = ("C1C", "C2W", "L1C", "L2W")
    zero_bias = not _has_bias(data / f"{NOTO}.gim.inx.gz", station=station)
    lat, lon = _header_pos(mid)
    print(f"{station} at ({lat:.3f}, {lon:.3f}), {_km(EPICENTRE, b=(lat, lon)):.0f} km from the epicentre: "
          f"{len(days)} days, codes {codes}, station bias {'zero' if zero_bias else 'CODE'}")  # fmt: skip
    with ProcessPoolExecutor(max_workers=6) as pool:
        v = np.array(list(pool.map(_vtec, [(data, station, d, codes, zero_bias) for d in days], chunksize=4)))
        drot = np.array(list(pool.map(day_drot, [(data, d) for d in days], chunksize=4)))
    np.savez(out, days=np.array(days), vtec=v, drot=drot, pos=np.array([lat, lon]))
    print(f"wrote {out}: {np.isfinite(v).mean():.3f} of vTEC bins filled, {np.isfinite(drot).mean():.3f} of DROT days")


# Spearman's rank correlation, without a SciPy dependency; ties are averaged.
def _spearman(x: np.ndarray, *, y: np.ndarray) -> float:
    def rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="stable")
        r = np.empty(len(a), float)
        r[order] = np.arange(len(a), dtype=float)
        for v in np.unique(a):
            m = a == v
            r[m] = r[m].mean()
        return r

    rx, ry = rank(x) - rank(x).mean(), rank(y) - rank(y).mean()
    den = float(np.sqrt((rx**2).sum() * (ry**2).sum()))
    return float((rx * ry).sum() / den) if den else float("nan")


# The window's deepest quiet-day PNA, and the window's lowest DROT-day value, per station, or None if unscorable.
def _depth(scored: dict[dt.date, tuple], *, ref: dt.date) -> float | None:
    have = [scored[d][0] for d in (ref - dt.timedelta(days=k) for k in range(1, WINDOW + 1))
            if d in scored and scored[d][3]]  # fmt: skip
    return max(have) if len(have) >= MIN_QUIET else None


def _drot_peak(drot: dict[dt.date, float], *, ref: dt.date) -> float | None:
    win = [ref - dt.timedelta(days=k) for k in DROT_WINDOW]
    return max(drot[d] for d in win) if all(d in drot for d in win) else None


def _stat(dist: dict[str, float], *, depth: dict[str, float | None]) -> tuple[float, int]:
    pairs = [(dist[s], d) for s, d in depth.items() if d is not None]
    if len(pairs) < MIN_STATIONS:
        return float("nan"), len(pairs)
    x = np.array([p[0] for p in pairs])
    y = np.array([p[1] for p in pairs])
    return _spearman(x, y=y), len(pairs)


def _test(out_dir: pathlib.Path, *, kp_path: str, dst_dir: str, catalogues: list[str]) -> None:
    kp, dst = _kp_f107(kp_path), _dst(dst_dir)
    quakes = set()
    for path in catalogues:
        with open(path) as fh:
            for r in csv.DictReader(fh):
                if (
                    float(r["mag"]) >= MIN_MAG
                    and _km(EPICENTRE, b=(float(r["latitude"]), float(r["longitude"]))) <= EXCLUDE_KM
                ):
                    quakes.add(dt.date.fromisoformat(r["time"][:10]))
    dist: dict[str, float] = {}
    pna: dict[str, dict[dt.date, tuple]] = {}
    drot: dict[str, dict[dt.date, float]] = {}
    for p in sorted(out_dir.glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        station = p.stem.upper()
        days = [dt.date.fromisoformat(s) for s in z["days"]]
        quiet = {d: d in kp and d in dst and kp[d][0] < 5 and dst[d] > -50 and kp[d][1] < 150 for d in days}
        dist[station] = _km(EPICENTRE, b=(float(z["pos"][0]), float(z["pos"][1])))
        pna[station] = _days(days, v=z["vtec"], quiet=quiet, centred=False)
        drot[station] = {d: float(x) for d, x in zip(days, z["drot"], strict=True) if np.isfinite(x)}
    kept = [s for s in dist if s not in DUPLICATE]
    span = sorted(set.intersection(*(set(drot[s]) for s in kept)))
    print(f"{len(dist)} stations, {len(span)} days held at all of them: {span[0]} to {span[-1]}")
    print("\nstation   km  Noto peak PNA  fires  Noto peak DROT")
    for s in sorted(dist, key=lambda s: dist[s]):
        d, r = _depth(pna[s], ref=NOTO), _drot_peak(drot[s], ref=NOTO)
        fires = any(pna[s][x][1] for x in (NOTO - dt.timedelta(days=k) for k in range(1, WINDOW + 1)) if x in pna[s])
        print(f"{s:7s} {dist[s]:5.0f}  {'unscorable' if d is None else f'{d:13.2f}'}  {fires!s:5s}  "
              f"{'unscorable' if r is None else f'{r:14.1f}'}")  # fmt: skip
    pool = [d for d in span if all(abs((d - q).days) > EXCLUDE_DAYS for q in quakes)]
    random.Random(SEED).shuffle(pool)
    for name, depth_of in (
        ("PNA depth", lambda s, c: _depth(pna[s], ref=c)),
        ("DROT", lambda s, c: _drot_peak(drot[s], ref=c)),
    ):
        rho, n = _stat(dist, depth={s: depth_of(s, NOTO) for s in kept})
        ctrl: list[float] = []
        for c in pool:
            if len(ctrl) == N_CONTROLS:
                break
            r, _ = _stat(dist, depth={s: depth_of(s, c) for s in kept})
            if np.isfinite(r):
                ctrl.append(r)
        beat = sum(r <= rho for r in ctrl)
        print(f"\n== {name} against distance: Noto rho {rho:+.3f} over {n} stations; controls median "
              f"{np.median(ctrl):+.3f}, range {min(ctrl):+.3f} to {max(ctrl):+.3f}; {beat} of {len(ctrl)} "
              f"at or below Noto's")  # fmt: skip


def main() -> None:
    """Run one station's series, or the spatial test over the series already written."""
    if sys.argv[1] == "series":
        _series(pathlib.Path(sys.argv[2]), station=sys.argv[3], out=pathlib.Path(sys.argv[4]))
    else:
        _test(pathlib.Path(sys.argv[2]), kp_path=sys.argv[3], dst_dir=sys.argv[4], catalogues=sys.argv[5:])


if __name__ == "__main__":
    main()
