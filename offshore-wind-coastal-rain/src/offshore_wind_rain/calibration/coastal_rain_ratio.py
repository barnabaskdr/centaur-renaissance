"""Frozen reproduce check: west/east Scottish coastal rain ratio on westerly and easterly 850 hPa wind days, 2000-2024.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.calibration.coastal_rain_ratio
(after sources.reanalysis_wind has fetched 2000-2024)"""

import numpy as np
import xarray as xr

YEARS = range(2000, 2025)
WIND_BOX = {"latitude": slice(58, 54), "longitude": slice(-4, 2)}  # ERA5 latitudes run north to south
LAT = (55.5, 58.5)
WEST_LON, EAST_LON = -4.5, -3.5  # west coast: lon < -4.5; east coast: lon > -3.5
MIN_SPEED = 5.0
WESTERLY, EASTERLY = (225, 315), (45, 135)  # direction the wind blows from, degrees


def coastal_mask(rr: xr.DataArray) -> xr.DataArray:
    """Return the land cells next to sea."""
    land = rr.notnull()
    sea_near = (~land).rolling(latitude=3, longitude=3, center=True, min_periods=1).max().astype(bool)
    return land & sea_near


def main() -> None:
    """Print the west/east coastal rain ratio on westerly and easterly wind days."""
    wind = xr.open_mfdataset([f"dl/era5_uv850_{y}.nc" for y in YEARS], engine="h5netcdf", combine="by_coords")
    tname = "valid_time" if "valid_time" in wind.dims else "time"
    box = wind.sel(WIND_BOX).mean(["latitude", "longitude"])
    daily = box.resample({tname: "1D"}).mean().load()
    u, v = daily["u"].values, daily["v"].values
    speed = np.hypot(u, v)
    frm = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
    days = daily[tname].values.astype("datetime64[D]")
    rr = xr.open_dataset("dl/rr_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")["rr"]
    rr = rr.sel(latitude=slice(*LAT), longitude=slice(-8, 0), time=slice("2000-01-01", "2024-12-31")).load()
    coast = coastal_mask(rr.isel(time=0))
    west = coast & (rr.longitude < WEST_LON)
    east = coast & (rr.longitude > EAST_LON)
    print(f"coastal cells: west {int(west.sum())}, east {int(east.sum())}")
    w_series = rr.where(west).mean(["latitude", "longitude"])
    e_series = rr.where(east).mean(["latitude", "longitude"])
    t = rr.time.values.astype("datetime64[D]")
    for name, (lo, hi) in {"westerly": WESTERLY, "easterly": EASTERLY}.items():
        pick = set(days[(speed > MIN_SPEED) & (frm >= lo) & (frm <= hi)].tolist())
        sel = np.array([d in pick for d in t.tolist()])
        wm, em = float(w_series[sel].mean()), float(e_series[sel].mean())
        print(f"{name}: {int(sel.sum())} days, west {wm:.2f} mm, east {em:.2f} mm, west/east {wm / em:.2f}")


if __name__ == "__main__":
    main()
