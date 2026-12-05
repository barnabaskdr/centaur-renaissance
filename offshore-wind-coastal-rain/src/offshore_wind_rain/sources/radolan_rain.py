"""Fetch DWD RADOLAN SF daily radar rain (2006-2024) and keep each day's 00:50 UTC 24-hour sum, cropped to the
German Bight and western Baltic, as one uint16 array per year in dl/radolan/; also the grid geometry.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.sources.radolan_rain YEAR... (one process per year)"""

import gzip
import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

BASE = "https://opendata.dwd.de/climate_environment/CDC/grids_germany/daily/radolan/historical/bin"
OUT = Path("dl/radolan")
ROWS, COLS = slice(550, 900), slice(100, 650)  # crop of the 900 x 900 national grid, row 0 south
NODATA, CLUTTER, VALUE = 0x2000, 0x8000, 0x0FFF  # header flag bits and the 12-bit value, in 0.1 mm
R_KM, X0, Y0 = 6370.04, -523.4622, -4658.6447  # DWD polar stereographic sphere and grid lower-left corner, km


def rowcol(lat: np.ndarray, *, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fractional national-grid row and column of a point, on the 60 N true-scale, 10 E stereographic plane."""
    p, d = np.radians(lat), np.radians(lon - 10.0)
    m = (1 + np.sin(np.radians(60.0))) / (1 + np.sin(p))
    return -R_KM * m * np.cos(p) * np.cos(d) - Y0, R_KM * m * np.cos(p) * np.sin(d) - X0


def latlon() -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre latitude and longitude of the crop, by inverting the stereographic plane."""
    r, c = np.mgrid[ROWS, COLS].astype(float) + 0.5
    x, y = c + X0, r + Y0
    rho = np.hypot(x, y)
    k = R_KM * (1 + np.sin(np.radians(60.0)))
    lat = np.degrees(np.pi / 2 - 2 * np.arctan(rho / k))
    return lat, 10.0 + np.degrees(np.arctan2(x, -y))


def _get(url: str) -> bytes:
    cmd = ["curl", "-sf", "--retry", "5", "--retry-all-errors", "--max-time", "600", url]
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def _grids(blob: bytes, *, name: str, days: dict[str, np.ndarray]) -> None:
    if name.endswith(".tar") or name.endswith(".tar.gz"):
        with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
            for m in tf.getmembers():
                f = tf.extractfile(m)
                if f is not None:
                    _grids(f.read(), name=m.name, days=days)
        return
    stamp = name.split("-")[2]
    if stamp[6:10] != "0050":
        return
    b = gzip.decompress(blob) if name.endswith(".gz") else blob
    body = b[b.index(b"\x03") + 1 :]
    if len(body) != 2 * 900 * 900:  # truncated files in the 2007 archive are skipped
        return
    grid = np.frombuffer(body, dtype="<u2").reshape(900, 900)
    days["20" + stamp[:6]] = grid[ROWS, COLS].copy()


def fetch(year: int) -> None:
    """Fetch one year of RADOLAN daily rain."""
    if (OUT / f"sf_{year}.npz").exists():
        return
    names = sorted(set(re.findall(r'href="(SF-?\d{6}\.tar\.gz)"', _get(f"{BASE}/{year}/").decode())))
    days = {}
    for n in names:
        _grids(_get(f"{BASE}/{year}/{n}"), name=n, days=days)
    keys = sorted(days)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"sf_{year}.npz", dates=np.array(keys), sf=np.stack([days[k] for k in keys]))
    print(f"{year}: {len(keys)} days from {len(names)} months")


if __name__ == "__main__":
    for y in sys.argv[1:]:
        fetch(year=int(y))
