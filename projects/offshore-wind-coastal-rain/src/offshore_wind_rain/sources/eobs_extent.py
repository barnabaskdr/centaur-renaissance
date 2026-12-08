"""Print an E-OBS file's variables, time span and grid, and count farms by year near the North Sea coasts.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.sources.eobs_extent"""

import json
from collections import Counter

import xarray as xr

NORTH_SEA = {"United Kingdom", "Germany", "Netherlands", "Belgium", "Denmark", "Norway"}


def main() -> None:
    """Print the E-OBS file's extent and time span."""
    ds = xr.open_dataset("dl/rr_ens_mean_0.1deg_reg_v33.0e.nc", engine="h5netcdf")
    print(ds)
    print(f"time {ds.time.values[0]} to {ds.time.values[-1]}")
    with open("dl/windfarmspoly.json") as fh:
        farms = [f["properties"] for f in json.load(fh)["features"]]
    live = [p for p in farms if p["status"] == "Production" and p["country"] in NORTH_SEA]
    print(f"{len(live)} producing farms in North Sea countries, {sum(1 for p in live if p['year'])} with a year")
    print(sorted(Counter(p["year"] for p in live if p["year"]).items()))


if __name__ == "__main__":
    main()
