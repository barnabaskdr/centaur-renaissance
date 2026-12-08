"""Frozen per-farm wind test: the IMERG event study's downwind-minus-upwind ring change for openings from 2023, whose
rain after opening no test has read, with each place's flow from ERA5 850 hPa wind at that place, against placebos.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.imerg_farm_wind fetch | check | run
(fetch needs EARTHDATA_USERNAME and EARTHDATA_PASSWORD; check runs it on synthetic rain with an injected effect)"""

import base64
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

from offshore_wind_rain.sources.reanalysis_wind import AREA
from offshore_wind_rain.tests import imerg_event_study as im

YEARS = (2023, 2024)  # openings whose after windows were never read: every earlier test ends its after windows by 2023
NEW = (2025, 2026)  # IMERG Final years fetched for this test; 2026 runs to its last published day
WIND_KM = 40.0  # a place's flow: the daily mean of ERA5 850 hPa u and v over grid points within this of its centre
MIN_POINTS = 4
URS = "https://urs.earthdata.nasa.gov/api/users/find_or_create_token"
DRAWS, SEED = 10_000, 20261208
INJECT = 0.2


# Earthdata Login's API returns the account's live bearer token, or makes one, for its username and password.
def _token() -> None:
    pair = f"{os.environ['EARTHDATA_USERNAME']}:{os.environ['EARTHDATA_PASSWORD']}".encode()
    auth = {"Authorization": f"Basic {base64.b64encode(pair).decode()}"}
    with urllib.request.urlopen(urllib.request.Request(URS, method="POST", headers=auth), timeout=60) as r:
        os.environ["EARTHDATA_BEARER_TOKEN"] = json.load(r)["access_token"]


def _year(y: int) -> str:
    out = im.OUT / f"{y}.npz"
    if out.exists():
        return f"{y}: kept"
    span = urllib.parse.quote(f'"{y}-01-01T00:00:00Z":"{y}-12-31T23:59:59Z"')
    q = f"subset=lat(49:61)&subset=lon(-10:15)&subset=time({span})&format=application/x-netcdf4&skipPreview=true"
    base = f"{im.HARMONY}/{im.COLLECTION}/ogc-api-coverages/1.0.0/collections/precipitation/coverage/rangeset"
    _, _, job = im._get(f"{base}?{q}")
    job = im.HARMONY + job if job.startswith("/") else job
    while (status := json.loads(im._get(job)[1]))["status"] not in ("successful", "failed", "canceled"):
        if status["status"] == "paused":
            im._get(f"{job}/resume")
        time.sleep(20)
    status = json.loads(im._get(f"{job}?page=1&limit=2000")[1])
    urls = [link["href"] for link in status["links"] if link.get("rel") == "data"]
    with ThreadPoolExecutor(max_workers=16) as pool:
        got = dict(pool.map(im._granule, urls))
    days = np.arange(np.datetime64(f"{y}-01-01"), max(got) + 1)  # a part year ends at its last published day
    if status["status"] != "successful" or set(got) != set(days):
        raise RuntimeError(f"{y}: job {status['status']}, {len(got)} of {len(days)} days")
    tmp = im.OUT / f"{y}.part.npz"
    np.savez_compressed(tmp, days=days, rain=np.stack([got[d] for d in days]))
    tmp.rename(out)
    return f"{y}: {len(days)} days, to {days[-1]}"


def fetch() -> None:
    """Fetch IMERG daily rain for the new years into dl/imerg/."""
    _token()
    for y in range(NEW[0], NEW[1] + 1):
        print(f"✅ {_year(y)}", flush=True)


def _era5() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ds = xr.open_mfdataset(sorted(Path("dl").glob("era5_uv850_*.nc")), engine="h5netcdf", combine="by_coords")
    tname = "valid_time" if "valid_time" in ds.dims else "time"
    daily = ds.squeeze(drop=True).resample({tname: "1D"}).mean().load()
    days = daily[tname].values.astype("datetime64[D]")
    return days, daily["latitude"].values, daily["longitude"].values, daily["u"].values, daily["v"].values


def flow(era5: tuple, *, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Daily speed and from-direction at a place, or None when too few ERA5 points lie near it."""
    _, glat, glon, u, v = era5
    mlat, mlon = np.meshgrid(glat, glon, indexing="ij")
    near = im._km(mlat, lon=mlon, lat0=lat, lon0=lon) <= WIND_KM
    if near.sum() < MIN_POINTS:
        return None
    mu, mv = u[:, near].mean(axis=1), v[:, near].mean(axis=1)
    return np.hypot(mu, mv), (np.degrees(np.arctan2(-mu, -mv)) + 360) % 360


def _inside(lat: float, *, lon: float) -> bool:
    return AREA[2] <= lat <= AREA[0] and AREA[1] <= lon <= AREA[3]


def main(check: bool) -> None:
    """Run the frozen per-farm wind test on IMERG rain."""
    every = im.farms()
    im.YEARS = YEARS  # ty: ignore[invalid-assignment] - the frozen study's event rules, on later openings
    found = im.events(every)
    water = im.sea()
    farm_dist = im._distance(np.any([f["mask"] for f in every], axis=0))
    era5 = _era5()
    files = [np.load(im.OUT / f"{y}.npz") for y in range(im.FIRST, NEW[1] + 1)]
    days = np.concatenate([z["days"] for z in files])
    if check:
        gen = np.random.default_rng(0)
        data = (gen.integers(0, 2, (len(days), im.NLAT, im.NLON), dtype=np.uint16) * 200).astype(np.uint16)
    else:
        data = np.concatenate([z["rain"] for z in files])
    keep = np.isin(days, era5[0])
    days, data = days[keep], data[keep]
    idx = np.searchsorted(era5[0], days)
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    print(f"days: {days[0]} to {days[-1]}; {len(found)} events", flush=True)
    usable = water & (farm_dist >= im.RING_KM[0])
    real, placebo = [], []
    for name, year, foot in found:
        dist = im._distance(foot)
        ring = (dist >= im.RING_KM[0]) & (dist <= im.RING_KM[1])
        fr0, fc0 = np.nonzero(foot)
        lr, lc = np.nonzero(ring)
        cr, cc = fr0.mean(), fc0.mean()
        ok = usable[lr, lc]
        b = im._bearing(lr, cols=lc, cr=cr, cc=cc)
        if (w := flow(era5, lat=im.LAT[0] + 0.1 * cr, lon=im.LON[0] + 0.1 * cc)) is None:
            raise ValueError(f"{name}: no ERA5 points within {WIND_KM} km")
        sp, fr = w[0][idx], w[1][idx]
        cells = im._cells(data, rows=lr[ok], cols=lc[ok])
        if check:
            down = np.zeros((len(days), int(ok.sum())), dtype=bool)
            for g in range(360 // im.FLOW_BIN):
                down[np.floor(fr / im.FLOW_BIN) == g] = im._near(b[ok], centre=((g + 0.5) * im.FLOW_BIN + 180) % 360)
            cells = np.where(down & (yr >= year + 1)[:, None], cells * (1 + INJECT), cells)
        d = im.change(*im.series(cells, b[ok], sp, fr), yr, year)
        after = int((np.isin(yr, range(year + 1, year + im.SPAN + 1))).sum())
        fakes = []
        for dr in range(-im.NLAT, im.NLAT + 1, im.PLACEBO_STEP):
            for dc in range(-im.NLON, im.NLON + 1, im.PLACEBO_STEP):
                rr, rc = lr + dr, lc + dc
                if rr.min() < 0 or rr.max() >= im.NLAT or rc.min() < 0 or rc.max() >= im.NLON:
                    continue
                if farm_dist[fr0 + dr, fc0 + dc].min() < im.FARM_FREE_KM or not water[fr0 + dr, fc0 + dc].all():
                    continue
                pk = usable[rr, rc]
                plat, plon = im.LAT[0] + 0.1 * (cr + dr), im.LON[0] + 0.1 * (cc + dc)
                if pk.sum() < im.MIN_SEA * ok.sum() or not _inside(plat, lon=plon):
                    continue
                if (w := flow(era5, lat=plat, lon=plon)) is None:
                    continue
                pb = im._bearing(rr, cols=rc, cr=cr + dr, cc=cc + dc)
                pc = im._cells(data, rows=rr[pk], cols=rc[pk])
                fakes.append(im.change(*im.series(pc, pb[pk], w[0][idx], w[1][idx]), yr, year))
        fakes = [x for x in fakes if np.isfinite(x)]
        real.append(d)
        placebo.append(np.array(fakes))
        lo, hi = np.percentile(fakes, [2.5, 97.5])
        print(
            f"{name} ({year}): {int(foot.sum())} footprint cells, {int(ok.sum())} sea ring cells, {after} after days; "
            f"change {d:+.1f}%; {len(fakes)} placebo places, their 2.5-97.5% {lo:+.1f} to {hi:+.1f}%",
            flush=True,
        )
    rng = np.random.default_rng(SEED)
    null = np.mean([rng.choice(p, DRAWS) for p in placebo], axis=0)
    pooled = float(np.mean(real))
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((np.abs(null) >= abs(pooled)).mean())
    print(f"{len(real)} events; pooled change {pooled:+.1f}%; placebo 95% band {lo:+.1f} to {hi:+.1f}%; p {p:.3f}")
    print(f"call: {'CHANGE' if p < 0.05 else 'NO DETECTABLE CHANGE'} (p below 0.05)")


if __name__ == "__main__":
    {"fetch": fetch, "check": lambda: main(check=True), "run": lambda: main(check=False)}[sys.argv[1]]()
