"""Fetch only the image rows a window reads from an HMI Rice-compressed Dopplergram (one tile per row, `1PB`
descriptors), by HTTP byte range from SUMS. Rows outside the range are pointed at the first kept tile, so the local
file decompresses whole and is exact on the kept rows only, which hold the whole flare-centred patch.
Usage: ranged_fetch.py check URL ROW (compares a ranged copy with the full frame)"""

import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits

ROWS = 200  # half-height kept, px: the 360 px patch spans at most 180 HMI rows each side of its centre
BLOCK = 2880
RATE = 1e6  # bytes/s per process: four save shards stay under 4 MB/s, leaving the home link for other downloads
_PACE = {"next": 0.0}
_LOCK = threading.Lock()


def _pace(n: int) -> None:
    with _LOCK:
        now = time.monotonic()
        _PACE["next"] = max(_PACE["next"], now) + n / RATE
        wait = _PACE["next"] - n / RATE - now
    if wait > 0:
        time.sleep(wait)


def _get(url: str, *, lo: int, hi: int) -> bytes:
    _pace(hi - lo)
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi - 1}"})
    for wait in (5, 15, 45, 120, 300, None):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"no range support at {url}: HTTP {r.status}")
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code not in (502, 503, 504) or wait is None:  # SUMS sheds load with 503 under parallel streams
                raise
        except urllib.error.URLError, TimeoutError:
            if wait is None:
                raise
        time.sleep(wait)
    raise AssertionError("unreachable")


def _header_end(buf: bytes, *, start: int) -> int:
    i = start
    while buf[i : i + 3] != b"END" or buf[i + 3 : i + 80].strip():
        i += 80
    return start + (-(-(i + 80 - start) // BLOCK)) * BLOCK


def fetch(url: str, dest: Path, centre: int) -> None:
    """Write DEST with exact image rows centre ± ROWS and every other row a copy of a kept one."""
    head = _get(url, lo=0, hi=4 * BLOCK)
    data0 = _header_end(head, start=_header_end(head, start=0))
    hdr = fits.Header.fromstring(head[_header_end(head, start=0) : data0].decode())
    if (hdr["NAXIS1"], hdr["TFORM1"][:3], hdr["ZTILE2"], hdr["ZCMPTYPE"]) != (8, "1PB", 1, "RICE_1"):
        raise ValueError(f"unexpected layout at {url}")
    rows = hdr["NAXIS2"]
    table = bytearray(_get(url, lo=data0, hi=data0 + 8 * rows))
    desc = [struct.unpack(">ii", table[8 * r : 8 * r + 8]) for r in range(rows)]
    lo, hi = max(centre - ROWS, 0), min(centre + ROWS + 1, rows)
    heap0 = data0 + hdr.get("THEAP", 8 * rows)
    h_lo, h_hi = min(desc[r][1] for r in range(lo, hi)), max(n + o for n, o in desc[lo:hi])
    heap = _get(url, lo=heap0 + h_lo, hi=heap0 + h_hi)
    for r in [*range(lo), *range(hi, rows)]:
        table[8 * r : 8 * r + 8] = struct.pack(">ii", *desc[lo])
    part = dest.with_suffix(".part")
    with open(part, "wb") as f:
        f.write(head[:data0])
        f.write(table)
        f.seek(heap0 + h_lo)
        f.write(heap)
        f.truncate(data0 + (-(-(8 * rows + hdr["PCOUNT"]) // BLOCK)) * BLOCK)
    part.replace(dest)  # a killed fetch leaves no file a resumed window would take as whole


def check(url: str, *, row: int) -> None:
    """Print the largest difference between a ranged copy and the full frame on the kept rows."""
    with tempfile.TemporaryDirectory() as d:
        full, part = Path(d) / "full.fits", Path(d) / "part.fits"
        urllib.request.urlretrieve(url, full)
        fetch(url=url, dest=part, centre=row)
        a, b = fits.getdata(full, 1), fits.getdata(part, 1)
        s = slice(row - ROWS, row + ROWS + 1)
        print(f"kept rows max |diff| {np.nanmax(np.abs(a[s] - b[s]))}; bytes {part.stat().st_blocks * 512} sparse")


if __name__ == "__main__":
    check(url=sys.argv[2], row=int(sys.argv[3]))
