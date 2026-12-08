"""Frozen farm event study: per farm, coastal rain on onshore minus offshore geostrophic-flow days, after opening minus
before, pooled over the five largest dated farms and ranked against placebo opening years.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.farm_event_study"""

import json

import numpy as np
import xarray as xr

from offshore_wind_rain.calibration.coastal_rain_ratio import MIN_SPEED, coastal_mask
from offshore_wind_rain.calibration.geostrophic_rain_ratio import LAT0, M_PER_DEG, PRESSURE_BOX, RHO, STRIDE, F

COUNTRIES = {"United Kingdom", "Germany", "Netherlands", "Belgium", "Denmark", "Norway"}
N_FARMS = 5
FIRST, LAST = 1961, 2025  # E-OBS years read; the before window is 10 years
BEFORE_YEARS = 10  # before window ends two years before opening, skipping the construction year
COAST_KM = 150.0
SECTOR = 45.0  # half-width, degrees, of the onshore and offshore flow sectors
MIN_CELLS = 30  # pressure cells a day's plane fit needs
DRAWS, SEED = 10_000, 20261124


def farms() -> list[dict]:
    """Five largest producing farms with a year, by capacity; centroid is the mean polygon vertex."""
    out = []
    with open("dl/windfarmspoly.json") as fh:
        for f in json.load(fh)["features"]:
            p = f["properties"]
            if not (str(p["status"]).lower().startswith("prod") and p["country"] in COUNTRIES and p["year"]):
                continue
            pts = np.array(_vertices(f["geometry"]["coordinates"]))
            out.append({"name": p["name"], "year": int(p["year"]), "mw": float(p["power_mw"] or 0),
                        "lon": float(pts[:, 0].mean()), "lat": float(pts[:, 1].mean())})  # fmt: skip
    return sorted(out, key=lambda f: -f["mw"])[:N_FARMS]


def _vertices(c: list) -> list:
    return [c] if isinstance(c[0], (int, float)) else [v for x in c for v in _vertices(x)]


def wind() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily geostrophic speed and from-direction, each day's plane fitted to its own valid pressure cells."""
    pp = xr.open_dataset("dl/pp_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")["pp"]
    pp = pp.sel({"time": slice(f"{FIRST}-01-01", f"{LAST}-12-31"), **PRESSURE_BOX})
    pp = pp.isel(latitude=slice(None, None, STRIDE), longitude=slice(None, None, STRIDE)).load()
    p = pp.values.reshape(pp.shape[0], -1) * 100.0
    lat, lon = np.meshgrid(pp.latitude.values, pp.longitude.values, indexing="ij")
    x = ((lon - lon.mean()) * M_PER_DEG * np.cos(np.radians(LAT0))).ravel()
    y = ((lat - lat.mean()) * M_PER_DEG).ravel()
    u, v = np.full(len(p), np.nan), np.full(len(p), np.nan)
    for i, row in enumerate(p):
        k = np.isfinite(row)
        if k.sum() >= MIN_CELLS:
            (_, dx, dy), *_ = np.linalg.lstsq(np.column_stack([np.ones(k.sum()), x[k], y[k]]), row[k])
            u[i], v[i] = -dy / (RHO * F), dx / (RHO * F)
    print(f"wind: {int(np.isfinite(u).sum())} of {len(u)} days with a plane fit")
    frm = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
    return pp.time.values.astype("datetime64[D]"), np.hypot(u, v), frm


def _km(lat: np.ndarray, *, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    a, b = np.radians(lat), np.radians(lat0)
    h = np.sin((a - b) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def _bearing(lat: float, *, lon: float, lat0: float, lon0: float) -> float:
    a, b, d = np.radians(lat), np.radians(lat0), np.radians(lon0 - lon)
    east, north = np.sin(d) * np.cos(b), np.cos(a) * np.sin(b) - np.sin(a) * np.cos(b) * np.cos(d)
    return float(np.degrees(np.arctan2(east, north)) % 360)


def _in(frm: np.ndarray, *, centre: float) -> np.ndarray:
    return np.abs((frm - centre + 180) % 360 - 180) <= SECTOR


def delta(rain: dict, *, on: dict, off: dict, opened: int, span: int) -> float:
    """Percent change, after minus before, of onshore-minus-offshore mean rain, over the before onshore mean."""
    before = range(opened - 1 - BEFORE_YEARS, opened - 1)
    after = range(opened + 1, opened + 1 + span)
    parts = {"ob": (on, before), "fb": (off, before), "oa": (on, after), "fa": (off, after)}
    m = {k: np.nanmean(np.concatenate([rain[y][w[y]] for y in yrs])) for k, (w, yrs) in parts.items()}
    return 100 * ((m["oa"] - m["fa"]) - (m["ob"] - m["fb"])) / m["ob"]


def main() -> None:
    """Run the frozen farm event study on E-OBS rain."""
    days, speed, frm = wind()
    rr_all = xr.open_dataset("dl/rr_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")["rr"]
    real, placebo = [], []
    for f in farms():
        rr = rr_all.sel(latitude=slice(f["lat"] - 1.5, f["lat"] + 1.5), longitude=slice(f["lon"] - 2.5, f["lon"] + 2.5),
                        time=slice(f"{FIRST}-01-01", f"{LAST}-12-31")).load()  # fmt: skip
        lat, lon = np.meshgrid(rr.latitude.values, rr.longitude.values, indexing="ij")
        cells = coastal_mask(rr.isel(time=0)).values & (_km(lat, lon=lon, lat0=f["lat"], lon0=f["lon"]) <= COAST_KM)
        series = rr.values[:, cells].mean(axis=1)
        b = _bearing(float(lat[cells].mean()), lon=float(lon[cells].mean()), lat0=f["lat"], lon0=f["lon"])
        t = rr.time.values.astype("datetime64[D]")
        idx = np.searchsorted(days, t)
        sp, fr = speed[idx], frm[idx]
        on_all, off_all = (sp > MIN_SPEED) & _in(fr, centre=b), (sp > MIN_SPEED) & _in(fr, centre=(b + 180) % 360)
        yr = t.astype("datetime64[Y]").astype(int) + 1970
        rain = {y: series[yr == y] for y in range(FIRST, LAST + 1)}
        on = {y: on_all[yr == y] for y in rain}
        off = {y: off_all[yr == y] for y in rain}
        span = LAST - f["year"]
        d = delta(rain, on=on, off=off, opened=f["year"], span=span)
        fakes = [y for y in range(FIRST + BEFORE_YEARS + 1, f["year"]) if y + span <= f["year"] - 2]
        pd_ = np.array([delta(rain, on=on, off=off, opened=y, span=span) for y in fakes])
        real.append(d)
        placebo.append(pd_)
        print(f"{f['name']} ({f['year']}, {f['mw']:.0f} MW): {int(cells.sum())} coastal cells, flow toward coast from "
              f"{b:.0f}°, onshore days {int(on_all.sum())}, offshore {int(off_all.sum())}; change {d:+.1f}% "
              f"after {span} years; placebo years {len(fakes)}, their 2.5-97.5% {np.percentile(pd_, 2.5):+.1f} to "
              f"{np.percentile(pd_, 97.5):+.1f}%")  # fmt: skip
    rng = np.random.default_rng(SEED)
    null = np.mean([rng.choice(p, DRAWS) for p in placebo], axis=0)
    pooled = float(np.mean(real))
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((np.abs(null) >= abs(pooled)).mean())
    print(f"pooled change {pooled:+.1f}%; placebo 95% band {lo:+.1f} to {hi:+.1f}%; two-sided p {p:.3f}")
    print(f"call: {'CHANGE' if p < 0.05 else 'NO DETECTABLE CHANGE'} (p below 0.05)")


if __name__ == "__main__":
    main()
