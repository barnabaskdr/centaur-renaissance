"""Fetch EURADCLIM 2.0 daily rain (KNMI's gauge-adjusted OPERA radar, 2 km, 2013-2022): from each monthly zip, read
only the 24-hour sums ending 00 UTC by HTTP range requests, crop them to the North Sea and western Baltic, one npz a
month in dl/euradclim/; needs KNMI_KEY.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.sources.euradclim_rain sample | month YYYYMM | stream"""

import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

OUT = Path("dl/euradclim")
DATASET = (
    "https://api.dataplatform.knmi.nl/open-data/v1/datasets/RAD_OPERA_24H_RAINFALL_ACCUMULATION_EURADCLIM/versions/2.0"
)
FIRST, LAST = 2013, 2022
A_M, INV_F = 6378137.0, 298.257223563  # the file's projdef: LAEA on WGS84, lat_0 55, lon_0 10
LAT0, LON0, X_0, Y_0, CELL = 55.0, 10.0, 1950000.0, -2100000.0, 2000.0
ROWS, COLS = slice(630, 1390), slice(250, 1160)  # crop of the 2200 x 1900 grid, row 0 north: 10 W-15 E, 49-61 N
NODATA, UNDETECT, KEEP_NODATA = -9999000.0, -8888000.0, 65535  # file sentinels; kept as uint16 hundredths of mm


def rowcol(lat: np.ndarray, *, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fractional full-grid row (0 at the top edge) and column of a point: Snyder's ellipsoidal LAEA, oblique aspect."""
    e2 = (2 - 1 / INV_F) / INV_F
    e = np.sqrt(e2)

    def q(phi: np.ndarray | float) -> np.ndarray:
        s = np.sin(phi)
        return (1 - e2) * (s / (1 - e2 * s**2) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))

    qp, p0 = q(np.pi / 2), np.radians(LAT0)
    rq = A_M * np.sqrt(qp / 2)
    b1, b = np.arcsin(q(p0) / qp), np.arcsin(q(np.radians(lat)) / qp)
    d = A_M * np.cos(p0) / np.sqrt(1 - e2 * np.sin(p0) ** 2) / (rq * np.cos(b1))
    lam = np.radians(lon - LON0)
    bb = rq * np.sqrt(2 / (1 + np.sin(b1) * np.sin(b) + np.cos(b1) * np.cos(b) * np.cos(lam)))
    x = bb * d * np.cos(b) * np.sin(lam) + X_0
    y = bb / d * (np.cos(b1) * np.sin(b) - np.sin(b1) * np.cos(b) * np.cos(lam)) + Y_0
    return -y / CELL, x / CELL


def _api(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": os.environ["KNMI_KEY"]})
    for attempt in range(360):  # the anonymous key is shared, and its hourly quota stayed spent for over an hour
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as err:
            if err.code != 429 or attempt == 359:
                raise
            time.sleep(60)
    return {}


class Remote:
    """A read-only, seekable view of a presigned URL, read ahead in blocks of HTTP range requests."""

    def __init__(self, url: str) -> None:
        self.url, self.pos, self.start, self.buf = url, 0, 0, b""
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def seekable(self) -> bool:
        """Report that the view is seekable."""
        return True

    def tell(self) -> int:
        """Return the read position."""
        return self.pos

    def seek(self, offset: int, *, whence: int = 0) -> int:
        """Move the read position."""
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, size: int = -1) -> bytes:
        """Read up to size bytes from the position."""
        end = self.size if size < 0 else min(self.size, self.pos + size)
        if end <= self.pos:
            return b""
        if not (self.start <= self.pos and end <= self.start + len(self.buf)):
            self.start, self.buf = self.pos, self._get(self.pos, end=min(self.size, max(end, self.pos + (4 << 20))))
        data = self.buf[self.pos - self.start : end - self.start]
        self.pos += len(data)
        return data

    def _get(self, start: int, *, end: int) -> bytes:
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    return r.read()
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(10)
        return b""


def _zip(month: str) -> zipfile.ZipFile:
    name = f"RAD_OPERA_24H_RAINFALL_ACCUMULATION_EURADCLIM_{month}_0002.zip"
    url = _api(f"{DATASET}/files/{name}/url")["temporaryDownloadUrl"]
    return zipfile.ZipFile(Remote(url))  # ty: ignore[no-matching-overload] - read, seek and tell are all ZipFile calls


def sample() -> None:
    """Print one month's zip contents and its first file's layout."""
    z = _zip("201601")
    names = z.namelist()
    print(len(names), names[:3], names[-2:])
    first = next(n for n in names if n.endswith(".h5"))
    with h5py.File(io.BytesIO(z.read(first))) as f:
        f.visititems(lambda k, v: print(k, dict(v.attrs), getattr(v, "shape", "")))


def _month(month: str) -> str:
    out = OUT / f"{month}.npz"
    if out.exists():
        return f"{month}: kept"
    OUT.mkdir(parents=True, exist_ok=True)
    z = _zip(month)
    days, rain = [], []
    for n in sorted(z.namelist()):
        if m := re.search(r"_(\d{8})0000\.h5$", n):
            with h5py.File(io.BytesIO(z.read(n))) as f:
                mm = f["dataset1/data1/data"][ROWS, COLS].astype(np.float64)
            keep = np.where(mm == UNDETECT, 0, np.clip(np.round(mm * 100), 0, KEEP_NODATA - 1))
            rain.append(np.where(mm == NODATA, KEEP_NODATA, keep).astype(np.uint16))
            end = m.group(1)
            days.append(
                np.datetime64(f"{end[:4]}-{end[4:6]}-{end[6:]}") - np.timedelta64(1, "D")
            )  # the sum ending 00 UTC is the day before
    tmp = OUT / f"{month}.part.npz"
    np.savez_compressed(tmp, days=np.array(days), rain=np.stack(rain))
    tmp.rename(out)
    return f"{month}: {len(days)} days"


def stream() -> None:
    """Fetch every month's daily rain into dl/euradclim/."""
    months = [f"{y}{m:02d}" for y in range(FIRST, LAST + 1) for m in range(1, 13)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for line in pool.map(_month, months):
            print(f"✅ {line}", flush=True)


if __name__ == "__main__":
    {"sample": sample, "stream": stream, "month": lambda: print(_month(sys.argv[2]))}[sys.argv[1]]()
