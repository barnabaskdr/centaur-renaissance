"""Frozen negative control for the event study: the same change on coasts with no producing farm within COAST_KM, with
each farm's years and flow sectors, and the farm-minus-control change ranked against placebo years.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.farm_free_control"""

import json

import numpy as np
import xarray as xr

from offshore_wind_rain.calibration.geostrophic_rain_ratio import PRESSURE_BOX
from offshore_wind_rain.tests.farm_event_study import (
    BEFORE_YEARS,
    COAST_KM,
    DRAWS,
    FIRST,
    LAST,
    MIN_SPEED,
    SEED,
    _bearing,
    _in,
    _km,
    _vertices,
    coastal_mask,
    delta,
    farms,
    wind,
)  # fmt: skip


def _all_producing() -> np.ndarray:
    pts = []
    with open("dl/windfarmspoly.json") as fh:
        for f in json.load(fh)["features"]:
            if str(f["properties"]["status"]).lower().startswith("prod"):
                v = np.array(_vertices(f["geometry"]["coordinates"]))
                pts.append((v[:, 1].mean(), v[:, 0].mean()))
    return np.array(pts)


def control_series() -> tuple[np.ndarray, np.ndarray]:
    """Daily mean rain over coastal cells in the pressure box with no producing farm within COAST_KM, and the days."""
    rr = xr.open_dataset("dl/rr_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")["rr"].sel(PRESSURE_BOX)
    first = rr.sel(time=f"{FIRST}-01-01").load()
    lat, lon = np.meshgrid(first.latitude.values, first.longitude.values, indexing="ij")
    free = coastal_mask(first).values
    for la, lo in _all_producing():
        free &= _km(lat, lon=lon, lat0=la, lon0=lo) > COAST_KM
    print(f"control: {int(free.sum())} farm-free coastal cells, "
          f"centre {lat[free].mean():.1f}N {lon[free].mean():.1f}E; "
          f"west of 4W {int((free & (lon < -4)).sum())}, east of 4E {int((free & (lon > 4)).sum())}")  # fmt: skip
    out, days = [], []
    for y in range(FIRST, LAST + 1):
        block = rr.sel(time=str(y)).values
        out.append(np.nanmean(block[:, free], axis=1))
        days.append(rr.sel(time=str(y)).time.values.astype("datetime64[D]"))
    return np.concatenate(days), np.concatenate(out)


def main() -> None:
    """Run the event study on the farm-free control coast."""
    days, speed, frm = wind()
    cdays, cseries = control_series()
    rr_all = xr.open_dataset("dl/rr_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")["rr"]
    yr = cdays.astype("datetime64[Y]").astype(int) + 1970
    sp, fr = speed[np.searchsorted(days, cdays)], frm[np.searchsorted(days, cdays)]
    real, placebo = [], []
    for f in farms():
        rr = rr_all.sel(latitude=slice(f["lat"] - 1.5, f["lat"] + 1.5), longitude=slice(f["lon"] - 2.5, f["lon"] + 2.5),
                        time=slice(f"{FIRST}-01-01", f"{LAST}-12-31")).load()  # fmt: skip
        lat, lon = np.meshgrid(rr.latitude.values, rr.longitude.values, indexing="ij")
        cells = coastal_mask(rr.isel(time=0)).values & (_km(lat, lon=lon, lat0=f["lat"], lon0=f["lon"]) <= COAST_KM)
        series = rr.values[:, cells].mean(axis=1)
        b = _bearing(float(lat[cells].mean()), lon=float(lon[cells].mean()), lat0=f["lat"], lon0=f["lon"])
        on_all, off_all = (sp > MIN_SPEED) & _in(fr, centre=b), (sp > MIN_SPEED) & _in(fr, centre=(b + 180) % 360)
        years = range(FIRST, LAST + 1)
        on, off = {y: on_all[yr == y] for y in years}, {y: off_all[yr == y] for y in years}
        farm = {y: series[yr == y] for y in years}
        ctrl = {y: cseries[yr == y] for y in years}
        span = LAST - f["year"]
        fd, cd = (
            delta(farm, on=on, off=off, opened=f["year"], span=span),
            delta(ctrl, on=on, off=off, opened=f["year"], span=span),
        )
        fakes = [y for y in range(FIRST + BEFORE_YEARS + 1, f["year"]) if y + span <= f["year"] - 2]
        pd_ = np.array(
            [
                delta(farm, on=on, off=off, opened=y, span=span) - delta(ctrl, on=on, off=off, opened=y, span=span)
                for y in fakes
            ]
        )
        real.append(fd - cd)
        placebo.append(pd_)
        print(f"{f['name']} ({f['year']}): farm coast {fd:+.1f}%, control coast {cd:+.1f}%, "
              f"difference {fd - cd:+.1f}%; "
              f"placebo 2.5-97.5% {np.percentile(pd_, 2.5):+.1f} to {np.percentile(pd_, 97.5):+.1f}%")  # fmt: skip
    rng = np.random.default_rng(SEED)
    null = np.mean([rng.choice(p, DRAWS) for p in placebo], axis=0)
    pooled = float(np.mean(real))
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((np.abs(null) >= abs(pooled)).mean())
    print(
        f"pooled farm-minus-control change {pooled:+.1f}%; "
        f"placebo 95% band {lo:+.1f} to {hi:+.1f}%; two-sided p {p:.3f}"
    )
    print(f"call: {'FARM-SPECIFIC' if p < 0.05 else 'NOT FARM-SPECIFIC'} (p below 0.05)")


if __name__ == "__main__":
    main()
