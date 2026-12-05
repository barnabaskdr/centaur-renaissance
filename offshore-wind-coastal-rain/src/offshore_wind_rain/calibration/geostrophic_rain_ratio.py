"""Amended reproduce check: the frozen coastal rain ratio, with daily wind as geostrophic flow from E-OBS pressure.
Replaces ERA5 850 hPa wind, which the CDS queue did not deliver.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.calibration.geostrophic_rain_ratio"""

import numpy as np
import xarray as xr

from offshore_wind_rain.calibration.coastal_rain_ratio import (
    EAST_LON,
    EASTERLY,
    LAT,
    MIN_SPEED,
    WEST_LON,
    WESTERLY,
    coastal_mask,
)

PRESSURE_BOX = {"latitude": slice(50, 62), "longitude": slice(-10, 12)}  # land around the North Sea
STRIDE = 5  # every fifth 0.1° cell, a 0.5° lattice for the plane fit
LAT0 = 56.0
RHO = 1.25  # kg/m³, near-surface air
F = 2 * 7.2921e-5 * np.sin(np.radians(LAT0))
M_PER_DEG = 111_320.0


def geostrophic(pp: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    """Return daily geostrophic u and v (m/s) from a plane fitted to sea-level pressure (hPa) over land cells."""
    p = pp.values.reshape(pp.shape[0], -1) * 100.0
    lat, lon = np.meshgrid(pp.latitude.values, pp.longitude.values, indexing="ij")
    x = ((lon - lon.mean()) * M_PER_DEG * np.cos(np.radians(LAT0))).ravel()
    y = ((lat - lat.mean()) * M_PER_DEG).ravel()
    keep = np.isfinite(p).all(axis=0)
    a = np.column_stack([np.ones(keep.sum()), x[keep], y[keep]])
    coef, *_ = np.linalg.lstsq(a, p[:, keep].T)
    dpdx, dpdy = coef[1], coef[2]
    print(f"pressure plane fitted on {int(keep.sum())} cells valid every day")
    return -dpdy / (RHO * F), dpdx / (RHO * F)


def main() -> None:
    """Print the west/east coastal rain ratio with geostrophic wind from E-OBS pressure."""
    pp = xr.open_dataset("dl/pp_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")["pp"]
    pp = pp.sel({"time": slice("2000-01-01", "2024-12-31"), **PRESSURE_BOX})
    pp = pp.isel(latitude=slice(None, None, STRIDE), longitude=slice(None, None, STRIDE)).load()
    u, v = geostrophic(pp=pp)
    speed = np.hypot(u, v)
    frm = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
    days = pp.time.values.astype("datetime64[D]")
    rr = xr.open_dataset("dl/rr_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")["rr"]
    rr = rr.sel(latitude=slice(*LAT), longitude=slice(-8, 0), time=slice("2000-01-01", "2024-12-31")).load()
    coast = coastal_mask(rr.isel(time=0))
    west = coast & (rr.longitude < WEST_LON)
    east = coast & (rr.longitude > EAST_LON)
    print(f"coastal cells: west {int(west.sum())}, east {int(east.sum())}")
    w_series = rr.where(west).mean(["latitude", "longitude"])
    e_series = rr.where(east).mean(["latitude", "longitude"])
    t = rr.time.values.astype("datetime64[D]")
    ratios = {}
    for name, (lo, hi) in {"westerly": WESTERLY, "easterly": EASTERLY}.items():
        pick = set(days[(speed > MIN_SPEED) & (frm >= lo) & (frm <= hi)].tolist())
        sel = np.array([d in pick for d in t.tolist()])
        wm, em = float(w_series[sel].mean()), float(e_series[sel].mean())
        ratios[name] = wm / em
        print(f"{name}: {int(sel.sum())} days, west {wm:.2f} mm, east {em:.2f} mm, west/east {wm / em:.2f}")
    ok = ratios["westerly"] > 1.5 and ratios["easterly"] < 1.0
    print(f"reproduce: {'PASS' if ok else 'FAIL'} (westerly above 1.5 and easterly below 1.0)")


if __name__ == "__main__":
    main()
