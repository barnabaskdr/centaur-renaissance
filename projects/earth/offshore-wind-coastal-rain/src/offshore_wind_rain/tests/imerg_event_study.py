"""Frozen IMERG event study: GPM IMERG Final daily rain (V07, 0.1 deg) over sea 3-40 km downwind minus upwind of a farm
footprint, four years after opening minus four years before, for clean 2006-2020 openings, against farm-free placebos.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.imerg_event_study fetch | check | run
(fetch needs EARTHDATA_BEARER_TOKEN; check runs the study on synthetic rain with an injected effect)"""

import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

from offshore_wind_rain.calibration.coastal_rain_ratio import MIN_SPEED
from offshore_wind_rain.tests.farm_event_study import wind
from offshore_wind_rain.tests.radar_event_study import _rings

OUT = Path("dl/imerg")
FIRST, LAST = 2001, 2024  # whole IMERG Final years; its 2025 ends in September
HARMONY = "https://harmony.earthdata.nasa.gov"
COLLECTION = "C2723754864-GES_DISC"  # GPM_3IMERGDF V07 in NASA's CMR
LON0, LAT0, NLON, NLAT = 1700, 1390, 250, 120  # global-grid index of the crop's first cell: 9.95 W, 49.05 N
FILL = 65535  # kept as uint16 hundredths of mm
RING_KM = (3.0, 40.0)
SECTOR = 45.0  # half-width, degrees, of the downwind and upwind sectors around the day's flow
FLOW_BIN = 15
MIN_VALID = 0.8  # share of a sector's cells a day needs with a value
FARM_FREE_KM = 50.0  # a placebo footprint keeps this far from every producing farm
PLACEBO_STEP = 2  # cells between candidate placebo shifts, on both axes
MIN_SEA = 0.5  # a placebo ring keeps at least this share of the event ring's sea cells
CLUSTER_KM = 20.0  # an event's footprint: every farm of its year within this distance of the anchor's polygon
CLASH_KM = 40.0  # an event is dropped if another farm opening inside its eight-year span lies this near
YEARS = (2006, 2020)  # openings with four before years from 2001 and four after years to 2024
SPAN = 4  # years in each window; the year before opening (construction) and the opening year are left out
MIN_MW = 150.0
BOX = (-10.0, 12.0, 50.0, 62.0)  # lon and lat bounds of the frozen geostrophic wind's pressure plane
DRAWS, SEED = 10_000, 20261125
INJECT = 0.2  # check: downwind rain after opening multiplied by 1 + INJECT

LAT = 49.05 + 0.1 * np.arange(NLAT)
LON = -9.95 + 0.1 * np.arange(NLON)


class _Keep(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None  # the redirect goes to a presigned S3 URL, which refuses the Earthdata bearer token


def _get(url: str, *, auth: bool = True) -> tuple[int, bytes, str]:
    headers = {"Authorization": f"Bearer {os.environ['EARTHDATA_BEARER_TOKEN']}"} if auth else {}
    for attempt in range(8):
        try:
            with urllib.request.build_opener(_Keep).open(
                urllib.request.Request(url, headers=headers), timeout=300
            ) as r:
                return r.status, r.read(), ""
        except urllib.error.HTTPError as err:
            if err.code in (302, 303, 307):
                return err.code, b"", err.headers["Location"]
            if err.code < 500 or attempt == 7:
                raise
        except OSError, urllib.error.URLError:
            if attempt == 7:
                raise
        time.sleep(15 * (attempt + 1))
    return 0, b"", ""


def _granule(url: str) -> tuple[np.datetime64, np.ndarray]:
    _, body, to = _get(url)
    body = _get(to, auth=False)[1] if to else body
    with tempfile.NamedTemporaryFile(suffix=".nc4") as tmp:
        tmp.write(body)
        tmp.flush()
        with h5py.File(tmp.name) as f:
            mm = f["precipitation"][0].T.astype(np.float64)  # lon, lat -> lat, lon
            if f["precipitation"].shape[1:] != (NLON, NLAT) or abs(float(f["lat"][0]) - LAT[0]) > 1e-3:
                raise ValueError(f"{url}: unexpected crop")
    day = url.split("3IMERG.")[1][:8]
    rain = np.where(mm < 0, FILL, np.clip(np.round(mm * 100), 0, FILL - 1)).astype(np.uint16)
    return np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}"), rain


def _year(y: int) -> str:
    out = OUT / f"{y}.npz"
    if out.exists():
        return f"{y}: kept"
    t = time.time()
    span = urllib.parse.quote(f'"{y}-01-01T00:00:00Z":"{y}-12-31T23:59:59Z"')
    q = f"subset=lat(49:61)&subset=lon(-10:15)&subset=time({span})&format=application/x-netcdf4&skipPreview=true"
    _, _, job = _get(f"{HARMONY}/{COLLECTION}/ogc-api-coverages/1.0.0/collections/precipitation/coverage/rangeset?{q}")
    job = HARMONY + job if job.startswith("/") else job
    while (status := json.loads(_get(job)[1]))["status"] not in ("successful", "failed", "canceled"):
        if status["status"] == "paused":  # Harmony hands back an earlier identical request's paused preview job
            _get(f"{job}/resume")
        time.sleep(20)
    status = json.loads(_get(f"{job}?page=1&limit=2000")[1])
    urls = [link["href"] for link in status["links"] if link.get("rel") == "data"]
    with ThreadPoolExecutor(max_workers=16) as pool:
        got = dict(pool.map(_granule, urls))
    days = np.arange(np.datetime64(f"{y}-01-01"), np.datetime64(f"{y + 1}-01-01"))
    if status["status"] != "successful" or set(got) != set(days):
        raise RuntimeError(f"{y}: job {status['status']}, {len(got)} of {len(days)} days")
    tmp = OUT / f"{y}.part.npz"
    np.savez_compressed(tmp, days=days, rain=np.stack([got[d] for d in days]))
    tmp.rename(out)
    return f"{y}: {len(days)} days in {time.time() - t:.0f} s"


def fetch() -> None:
    """Fetch each year's IMERG daily rain over the crop into dl/imerg/."""
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for line in pool.map(_year, range(FIRST, LAST + 1)):
            print(f"✅ {line}", flush=True)


def rain() -> tuple[np.ndarray, np.ndarray]:
    """Return the IMERG days and daily rain over the crop."""
    files = [np.load(OUT / f"{y}.npz") for y in range(FIRST, LAST + 1)]
    return np.concatenate([z["days"] for z in files]), np.concatenate([z["rain"] for z in files])


def sea() -> np.ndarray:
    """Crop cells E-OBS leaves empty on every day of 2001, i.e. sea, on the same 0.1 deg centres."""
    rr = xr.open_dataset("dl/rr_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")["rr"]
    rr = rr.sel(time=slice("2001-01-01", "2001-12-31")).sel(latitude=slice(49.0, 61.0), longitude=slice(-10.0, 15.0))
    if rr.shape[1:] != (NLAT, NLON):
        raise ValueError(f"E-OBS crop {rr.shape[1:]} does not share IMERG's cell centres")
    return np.isnan(rr.values).all(axis=0)


def _km(lat: np.ndarray, *, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    a, b = np.radians(lat), np.radians(lat0)
    h = np.sin((a - b) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def _distance(mask: np.ndarray) -> np.ndarray:
    glat, glon = np.meshgrid(LAT, LON, indexing="ij")
    best = np.full(mask.shape, np.inf)
    for i, j in zip(*np.nonzero(mask), strict=True):
        best = np.minimum(best, _km(glat, lon=glon, lat0=LAT[i], lon0=LON[j]))
    return best


def farms() -> list[dict]:
    """Each producing farm's name, year (0 if none), MW and crop footprint mask of 0.1 deg cells."""
    glat, glon = np.meshgrid(LAT, LON, indexing="ij")
    out = []
    with open("dl/windfarmspoly.json") as fh:
        for f in json.load(fh)["features"]:
            p = f["properties"]
            if not str(p["status"]).lower().startswith("prod"):
                continue
            mask = np.zeros((NLAT, NLON), dtype=bool)
            for ring in _rings(f["geometry"]):
                v = np.array(ring, dtype=float)
                inside = np.zeros(mask.shape, dtype=bool)
                for k in range(len(v) - 1):
                    (x0, y0), (x1, y1) = v[k], v[k + 1]
                    cross = (y0 > glat) != (y1 > glat)
                    inside ^= cross & (glon < x0 + (glat - y0) * (x1 - x0) / (y1 - y0 + 1e-12))
                mask |= inside
                i, j = np.round((v[:, 1] - LAT[0]) / 0.1).astype(int), np.round((v[:, 0] - LON[0]) / 0.1).astype(int)
                ok = (i >= 0) & (i < NLAT) & (j >= 0) & (j < NLON)
                mask[i[ok], j[ok]] = True
            if mask.any():
                v = np.concatenate([np.array(r, dtype=float) for r in _rings(f["geometry"])])
                out.append({"name": p["name"], "year": int(p["year"] or 0), "mw": float(p["power_mw"] or 0),
                            "lon": float(v[:, 0].mean()), "lat": float(v[:, 1].mean()), "mask": mask})  # fmt: skip
    return out


def events(every: list[dict]) -> list[tuple[str, int, np.ndarray]]:
    """Each clean event's name, opening year and footprint mask, by the frozen cluster and clash rules."""
    out, used = [], set()
    for f in sorted(every, key=lambda f: (f["year"], f["name"])):
        if f["name"] in used or not YEARS[0] <= f["year"] <= YEARS[1]:
            continue
        if not (BOX[0] <= f["lon"] <= BOX[1] and BOX[2] <= f["lat"] <= BOX[3]):
            continue
        dist = _distance(f["mask"])
        group = [g for g in every if g["year"] == f["year"] and dist[g["mask"]].min() <= CLUSTER_KM]
        used |= {g["name"] for g in group}
        if sum(g["mw"] for g in group) < MIN_MW:
            continue
        foot = np.any([g["mask"] for g in group], axis=0)
        near = _distance(foot)
        span = range(f["year"] - SPAN - 1, f["year"] + SPAN + 1)
        names = {g["name"] for g in group}
        if any(g["year"] in span and g["name"] not in names and near[g["mask"]].min() <= CLASH_KM for g in every):
            continue
        out.append(("+".join(sorted(names)), f["year"], foot))
    return out


def _near(a: np.ndarray, *, centre: float) -> np.ndarray:
    return np.abs((a - centre + 180) % 360 - 180) <= SECTOR


def series(cells: np.ndarray, bearing: np.ndarray, speed: np.ndarray, frm: np.ndarray) -> tuple[np.ndarray, ...]:
    """Daily downwind and upwind ring means (mm), NaN on a day with too few valid cells or too little flow."""
    down, up = np.full(len(speed), np.nan), np.full(len(speed), np.nan)
    group = np.floor(frm / FLOW_BIN)
    for g in range(360 // FLOW_BIN):
        today = (speed > MIN_SPEED) & (group == g)
        centre = (g + 0.5) * FLOW_BIN
        for out, side in ((down, _near(bearing, centre=(centre + 180) % 360)), (up, _near(bearing, centre=centre))):
            if not side.any():
                continue
            v = cells[today][:, side]
            ok = np.isfinite(v).mean(axis=1) >= MIN_VALID
            out[today] = np.where(ok, np.nanmean(v, axis=1), np.nan)
    return down, up


def change(down: np.ndarray, up: np.ndarray, yr: np.ndarray, year: int) -> float:
    """Percent change, after minus before, of downwind-minus-upwind ring rain over the before upwind mean."""
    ok = np.isfinite(down) & np.isfinite(up)
    before = ok & (yr >= year - SPAN - 1) & (yr <= year - 2)
    after = ok & (yr >= year + 1) & (yr <= year + SPAN)
    diff = down - up
    return float(100 * (diff[after].mean() - diff[before].mean()) / up[before].mean())


def _cells(data: np.ndarray, *, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    v = data[:, rows, cols].astype(np.float32)
    v[v == FILL] = np.nan
    return v / 100


def _bearing(rows: np.ndarray, *, cols: np.ndarray, cr: float, cc: float) -> np.ndarray:
    lat = LAT[0] + 0.1 * cr
    return np.degrees(np.arctan2((cols - cc) * np.cos(np.radians(lat)), rows - cr)) % 360


def main(check: bool) -> None:
    """Run the frozen event study on IMERG rain."""
    every = farms()
    found = events(every)
    water = sea()
    farm_dist = _distance(np.any([f["mask"] for f in every], axis=0))
    wdays, speed, frm = wind()
    if check:
        days = np.arange(np.datetime64(f"{FIRST}-01-01"), np.datetime64(f"{LAST + 1}-01-01"))
        gen = np.random.default_rng(0)
        data = (gen.integers(0, 2, (len(days), NLAT, NLON), dtype=np.uint16) * 200).astype(np.uint16)
    else:
        days, data = rain()
    keep = np.isin(days, wdays)
    days, data = days[keep], data[keep]
    idx = np.searchsorted(wdays, days)
    sp, fr = speed[idx], frm[idx]
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    usable = water & (farm_dist >= RING_KM[0])
    real, placebo = [], []
    for name, year, foot in found:
        dist = _distance(foot)
        ring = (dist >= RING_KM[0]) & (dist <= RING_KM[1])
        fr0, fc0 = np.nonzero(foot)
        lr, lc = np.nonzero(ring)
        cr, cc = fr0.mean(), fc0.mean()
        ok = usable[lr, lc]
        b = _bearing(lr, cols=lc, cr=cr, cc=cc)
        cells = _cells(data, rows=lr[ok], cols=lc[ok])
        if check:
            down = np.zeros((len(days), int(ok.sum())), dtype=bool)
            for g in range(360 // FLOW_BIN):
                down[np.floor(fr / FLOW_BIN) == g] = _near(b[ok], centre=((g + 0.5) * FLOW_BIN + 180) % 360)
            cells = np.where(down & (yr >= year + 1)[:, None], cells * (1 + INJECT), cells)
        d = change(*series(cells, b[ok], sp, fr), yr, year)
        fakes = []
        for dr in range(-NLAT, NLAT + 1, PLACEBO_STEP):
            for dc in range(-NLON, NLON + 1, PLACEBO_STEP):
                rr, rc = lr + dr, lc + dc
                if rr.min() < 0 or rr.max() >= NLAT or rc.min() < 0 or rc.max() >= NLON:
                    continue
                if farm_dist[fr0 + dr, fc0 + dc].min() < FARM_FREE_KM or not water[fr0 + dr, fc0 + dc].all():
                    continue
                pk = usable[rr, rc]
                if pk.sum() < MIN_SEA * ok.sum():
                    continue
                pb = _bearing(rr, cols=rc, cr=cr + dr, cc=cc + dc)
                fakes.append(change(*series(_cells(data, rows=rr[pk], cols=rc[pk]), pb[pk], sp, fr), yr, year))
        fakes = [x for x in fakes if np.isfinite(x)]
        real.append(d)
        placebo.append(np.array(fakes))
        lo, hi = np.percentile(fakes, [2.5, 97.5])
        print(f"{name} ({year}): {int(foot.sum())} footprint cells, {int(ok.sum())} sea ring cells; change {d:+.1f}%; "
              f"{len(fakes)} placebo places, their 2.5-97.5% {lo:+.1f} to {hi:+.1f}%", flush=True)  # fmt: skip
    rng = np.random.default_rng(SEED)
    null = np.mean([rng.choice(p, DRAWS) for p in placebo], axis=0)
    pooled = float(np.mean(real))
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((np.abs(null) >= abs(pooled)).mean())
    print(
        f"{len(real)} events; pooled change {pooled:+.1f}%; "
        f"placebo 95% band {lo:+.1f} to {hi:+.1f}%; two-sided p {p:.3f}"
    )
    print(f"call: {'CHANGE' if p < 0.05 else 'NO DETECTABLE CHANGE'} (p below 0.05)")


if __name__ == "__main__":
    {"fetch": fetch, "check": lambda: main(check=True), "run": lambda: main(check=False)}[sys.argv[1]]()
