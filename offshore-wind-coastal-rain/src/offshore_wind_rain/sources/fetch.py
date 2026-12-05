"""Rebuild dl/ from the sources data/manifest.yaml names, skipping what is on disk: EMODnet farm polygons, E-OBS rain and
pressure, KNMI station files, then the RADOLAN, EURADCLIM, KNMI radar, IMERG and ERA5 crops through their own fetchers.
Needs KNMI_KEY, EARTHDATA_BEARER_TOKEN and a CDS token; EMODnet and the station files are live, so they can differ.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.sources.fetch"""

import urllib.request
import zipfile
from pathlib import Path

from offshore_wind_rain.sources import euradclim_rain as euradclim
from offshore_wind_rain.sources import radolan_rain as radolan
from offshore_wind_rain.sources import reanalysis_wind as era5
from offshore_wind_rain.tests import dutch_coast_test as coast
from offshore_wind_rain.tests import imerg_event_study as imerg

DL = Path("dl")
EOBS = "https://knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/Grid_0.1deg_reg_ensemble/"
FILES = {
    "windfarmspoly.json": "https://ows.emodnet-humanactivities.eu/wfs?service=WFS&version=2.0.0&request=GetFeature"
    "&typeNames=emodnet:windfarmspoly&outputFormat=application/json",
    "rr_ens_mean_0.1deg_reg_v33.0e.nc": EOBS + "rr_ens_mean_0.1deg_reg_v33.0e.nc",
    "pp_ens_mean_0.1deg_reg_v33.0e.nc": EOBS + "pp_ens_mean_0.1deg_reg_v33.0e.nc",
}
STATIONS = (209, 252, 285, 320, 321)
STATION_URL = "https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/daggegevens/etmgeg_{stn}.zip"
RADOLAN_YEARS = range(2006, 2025)
ERA5_YEARS = (1994, 2025)  # the sea tests read 2001-2024; earlier years only widen the wind check


def _download(url: str, *, path: Path) -> None:
    if path.exists():
        return
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as reply, part.open("wb") as out:
        while chunk := reply.read(1 << 20):
            out.write(chunk)
    part.replace(path)
    print(f"✅ {path}", flush=True)


def main() -> None:
    """Fetch every input in turn; each fetcher keeps what is already on disk."""
    DL.mkdir(exist_ok=True)
    for name, url in FILES.items():
        _download(url=url, path=DL / name)
    for stn in STATIONS:
        _download(url=STATION_URL.format(stn=stn), path=DL / f"etmgeg_{stn}.zip")
        with zipfile.ZipFile(DL / f"etmgeg_{stn}.zip") as z:
            z.extract(f"etmgeg_{stn}.txt", DL)
    for year in RADOLAN_YEARS:
        radolan.fetch(year=year)
    euradclim.stream()
    coast.stream()
    imerg.fetch()
    era5.main(first=ERA5_YEARS[0], last=ERA5_YEARS[1])


if __name__ == "__main__":
    main()
