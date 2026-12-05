"""The DTSF preprint's (10.5194/egusphere-2026-2310) agreement rule over every held-out M7+ quake: a quiet day in
-21..-1 on which epicentre GIM TEC, ERA5 SLHF and NOAA OLR all leave +-1.4 MAD-sigma of their 15-day trailing baseline,
against seeded random windows at the same epicentres (probe.md, freeze of 2026-11-20). `fetch` reads ERA5 SLHF from
CDS's point time series, since its gridded daily dataset refuses parallel requests. Arguments: fetch or a step name"""

import csv
import datetime as dt
import io
import json
import math
import os
import random
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

import cdsapi
import netCDF4
import numpy as np
import requests

from quake_precursors.claims.mexico_rule import _gc, _series
from quake_precursors.heldout.heldout_run import _strata

SEED = 2026112003
WINDOW, BASE, Z, CONTROLS, NEAR_KM, NEAR_DAYS = 21, 15, 1.4, 20, 2000, 30
KP_MAX, DST_MIN, F107_MAX = 4.0, -30.0, 160.0  # the preprint's quiet screen: Kp*10 < 40, Dst > -30 nT, F10.7 < 160
DECIDING, REPLICATION = "hourly", "held"
P_BAR, GAP_BAR, REP_BAR, KILL_RATE = 0.01, 0.10, 0.05, 0.30
ERA5 = Path("data/era5_slhf_daily.jsonl")
OLR = Path("data/olr.day.mean.nc")


def _eqs() -> list[tuple[dt.date, float, float]]:
    with Path("data/usgs_m7_heldout.csv").open() as f:
        return [
            (dt.date.fromisoformat(r["time"][:10]), float(r["latitude"]), float(r["longitude"]))
            for r in csv.DictReader(f)
        ]


def _key(lat: float, lon: float) -> str:
    return f"{lat:.4f},{lon:.4f}"


def _done() -> dict[str, dict]:
    rows = [json.loads(x) for x in ERA5.read_text().splitlines()] if ERA5.exists() else []
    return {r["key"]: r for r in rows}


def fetch() -> None:
    """Fetch each epicentre's hourly SLHF as UTC daily means, one CDS point request per site; done sites are kept."""
    st = _strata()
    first, last = min(s.first for s in st), max(s.last_map for s in st)
    hourly = next(s for s in st if s.name == DECIDING)
    todo = sorted(
        {(d, lat, lon) for d, lat, lon in _eqs() if abs(lat) <= 85 and _key(lat, lon) not in _done()},
        key=lambda e: (not hourly.first <= e[0] <= hourly.last_map, e),
    )
    todo = [(lat, lon) for _, lat, lon in todo]  # the deciding stratum's epicentres first
    client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=os.environ["CDS_API_KEY"], quiet=True)
    lock = threading.Lock()

    def one(site: tuple[float, float]) -> None:
        req = {
            "variable": ["surface_latent_heat_flux"],
            "location": {"latitude": site[0], "longitude": site[1]},
            "date": [f"{first}/{last}"],
            "data_format": "csv",
        }
        tmp = Path(f"data/era5_ts_{os.getpid()}_{threading.get_ident()}.zip")
        while True:
            try:
                client.retrieve(name="reanalysis-era5-single-levels-timeseries", request=req, target=str(tmp))
                break
            except requests.HTTPError as err:
                if "queued requests" not in str(err):
                    raise
                time.sleep(20)  # CDS rejects a request past its per-user queue limit instead of queueing it
        with zipfile.ZipFile(tmp) as z, z.open(z.namelist()[0]) as raw:
            rows = list(csv.DictReader(io.TextIOWrapper(raw)))
        tmp.unlink()
        days: dict[str, list[float]] = {}
        for r in rows:
            days.setdefault(r["valid_time"][:10], []).append(float(r["slhf"]))
        hours = [days.get(str(first + dt.timedelta(days=i)), []) for i in range((last - first).days + 1)]
        v = [sum(h) / 24 if len(h) == 24 else None for h in hours]
        line = {"key": _key(*site), "grid": [rows[0]["latitude"], rows[0]["longitude"]], "first": str(first), "v": v}
        with lock, ERA5.open("a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"got {_key(*site)}", flush=True)

    with ThreadPoolExecutor(int(os.environ.get("CDS_THREADS", "4"))) as pool:
        list(pool.map(one, todo))


def _slhf(first: dt.date, *, n: int, sites: list[tuple[float, float]]) -> np.ndarray:
    done = _done()
    out = np.full((n, len(sites)), np.nan)
    for j, site in enumerate(sites):
        rec = done[_key(*site)]
        off = (first - dt.date.fromisoformat(rec["first"])).days
        v = np.array([np.nan if x is None else x for x in rec["v"]], float)[off : off + n]
        out[: len(v), j] = v
    return out


def _olr(first: dt.date, *, n: int, sites: list[tuple[float, float]]) -> np.ndarray:
    with netCDF4.Dataset(OLR) as d:
        hours = d["time"][:].astype(int)
        days = [dt.date(1800, 1, 1) + dt.timedelta(hours=int(h)) for h in hours]
        i0 = days.index(first)
        v = np.ma.filled(d["olr"][i0 : i0 + n].astype(float), np.nan)
    out = np.full((n, len(sites)), np.nan)
    for j, (lat, lon) in enumerate(sites):
        y, x = (90 - lat) / 2.5, (lon % 360) / 2.5
        y0, x0 = int(math.floor(y)), int(math.floor(x))
        fy, fx = y - y0, x - x0
        y1, x1 = min(y0 + 1, 72), (x0 + 1) % 144
        out[: v.shape[0], j] = (
            v[:, y0, x0] * (1 - fy) * (1 - fx) + v[:, y0, x1] * (1 - fy) * fx
            + v[:, y1, x0] * fy * (1 - fx) + v[:, y1, x1] * fy * fx
        )  # fmt: skip
    return out


def _quiet(first: dt.date, *, n: int) -> np.ndarray:
    pos = {first + dt.timedelta(days=i): i for i in range(n)}
    ok = np.zeros(n, bool)
    for line in Path("data/kp_heldout.txt").read_text().splitlines():
        f = line.split()
        if line.startswith("#") or (d := dt.date(int(f[0]), int(f[1]), int(f[2]))) not in pos:
            continue
        ok[pos[d]] = max(map(float, f[7:15])) < KP_MAX and 0 <= float(f[25]) < F107_MAX
    last = first + dt.timedelta(days=n - 1)
    for y in range(first.year, last.year + 1):
        for line in Path(f"data/omni/omni2_{y}.dat").read_text().splitlines():
            f = line.split()
            d = dt.date(int(f[0]), 1, 1) + dt.timedelta(days=int(f[1]) - 1)
            if d in pos and float(f[40]) != 99999 and float(f[40]) <= DST_MIN:
                ok[pos[d]] = False
    return ok


def _anom(x: np.ndarray) -> np.ndarray:
    out = np.zeros(len(x), bool)
    for i in range(BASE, len(x)):
        b = x[i - BASE : i]
        med = np.median(b)
        mad = 1.4826 * np.median(np.abs(b - med))
        out[i] = mad > 0 and abs(x[i] - med) >= Z * mad
    return out


def _fires(params: list[np.ndarray], *, flags: np.ndarray, quiet: np.ndarray, i_ref: int) -> bool | None:
    lo = i_ref - WINDOW - BASE
    if lo < 0 or i_ref > len(quiet) or any(np.isnan(p[lo:i_ref]).any() for p in params):
        return None
    return bool((flags[i_ref - WINDOW : i_ref] & quiet[i_ref - WINDOW : i_ref]).any())


def _stratum(name: str) -> tuple[list[bool], list[bool]]:
    s = next(x for x in _strata() if x.name == name)
    arr = np.load(s.stack, mmap_mode="r")
    n = arr.shape[0]
    eqs = _eqs()
    use = [e for e in eqs if s.first <= e[0] <= s.last_map and abs(e[1]) <= 85]
    sites = [(lat, lon) for _, lat, lon in use]
    slhf, olr, quiet = (
        _slhf(first=s.first, n=n, sites=sites),
        _olr(first=s.first, n=n, sites=sites),
        _quiet(s.first, n=n),
    )
    rng = random.Random(SEED)
    ev: list[bool] = []
    ct: list[bool] = []
    for j, (day, lat, lon) in enumerate(use):
        with np.errstate(all="ignore"):
            tec = np.nanmean(_series(arr=arr, lat=lat, lon=lon), axis=1)
        params = [tec, slhf[:, j], olr[:, j]]
        flags = _anom(np.nan_to_num(tec)) & _anom(np.nan_to_num(slhf[:, j])) & _anom(np.nan_to_num(olr[:, j]))
        i_ref = (day - s.first).days
        if (hit := _fires(params=params, flags=flags, quiet=quiet, i_ref=i_ref)) is None:
            continue
        ev.append(hit)
        near = [(e[0] - s.first).days for e in eqs if _gc(lat, b=lon, c=e[1], d=e[2]) <= NEAR_KM]
        cands = [i for i in range(WINDOW + BASE, n) if all(abs(i - m) > NEAR_DAYS for m in near)]
        for i in rng.sample(cands, min(CONTROLS, len(cands))):
            if (g := _fires(params=params, flags=flags, quiet=quiet, i_ref=i)) is not None:
                ct.append(g)
    return ev, ct


def _line(ev: list[bool], ct: list[bool]) -> tuple[int, int, float, float]:
    n, h, p = len(ev), sum(ev), sum(ct) / len(ct)
    return h, n, p, sum(comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(h, n + 1))


def score() -> None:
    """Score both strata and print the frozen line."""
    (h, n, p, pv), (rh, rn, rp, rpv) = (_line(*_stratum(x)) for x in (DECIDING, REPLICATION))
    passes = pv < P_BAR and h / n - p >= GAP_BAR and rpv < REP_BAR and rh / rn > rp
    print(
        f"DTS3: hourly {h}/{n} vs {p:.3f} P {pv:.4f} gap {h / n - p:+.3f}; 2-hourly {rh}/{rn} vs {rp:.3f} P {rpv:.4f}"
    )
    print(f"gap {rh / rn - rp:+.3f}{' PASS' if passes else ' FAIL'}; hourly control below {KILL_RATE}: {p < KILL_RATE}")


def deciding() -> None:
    """Print the hourly stratum's line alone; failing it fails the test whatever the 2-hourly stratum shows."""
    h, n, p, pv = _line(*_stratum(DECIDING))
    alive = pv < P_BAR and h / n - p >= GAP_BAR
    print(f"DTS3 hourly {h}/{n} vs {p:.3f} P {pv:.4f} gap {h / n - p:+.3f} {'open' if alive else 'FAIL'}")
    print(f"hourly control below {KILL_RATE}: {p < KILL_RATE}")


if __name__ == "__main__":
    steps = {"fetch": fetch, "score": score, "deciding": deciding}
    usage = "usage: dtsf_agreement_rule.py fetch|score|deciding"
    steps[sys.argv[1]]() if len(sys.argv) == 2 and sys.argv[1] in steps else sys.exit(usage)
