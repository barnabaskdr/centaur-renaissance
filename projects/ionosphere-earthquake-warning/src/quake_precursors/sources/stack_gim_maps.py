"""Stack the 2023-2025 CODE GIM hourly maps (from the ionosphere-precursor-test download) into one float32 array.
Arguments: DIR OUT FIRST_DAY LAST_DAY"""

import datetime as dt
import glob
import gzip
import sys

import numpy as np

D, OUT = sys.argv[1], sys.argv[2]


def read_ionex(path):
    """Read a gzipped IONEX file's TEC maps and grid."""
    with gzip.open(path, "rt") as fh:
        lines = fh.read().splitlines()
    exp, i = -1, 0
    la1 = la2 = dla = lo1 = lo2 = dlo = float("nan")
    for i, ln in enumerate(lines):  # noqa: B007 - i marks the header end after the loop
        lab = ln[60:].strip()
        if lab == "EXPONENT":
            exp = int(ln[:6])
        if lab == "LAT1 / LAT2 / DLAT":
            la1, la2, dla = map(float, ln[:60].split())
        if lab == "LON1 / LON2 / DLON":
            lo1, lo2, dlo = map(float, ln[:60].split())
        if lab == "END OF HEADER":
            break
    nlat, nlon = round((la2 - la1) / dla) + 1, round((lo2 - lo1) / dlo) + 1
    maps, row, rowvals, ep, in_map = [], None, [], None, False
    cur = np.full((nlat, nlon), np.nan)
    for ln in lines[i + 1 :]:
        lab = ln[60:].strip()
        if lab == "START OF TEC MAP":
            cur, row, in_map = np.full((nlat, nlon), np.nan), None, True
        elif lab == "EPOCH OF CURRENT MAP":
            y, mo, d, h, mi, s = map(int, ln[:36].split()[:6])
            ep = dt.datetime(y, mo, d, h, mi, s)
        elif lab == "LAT/LON1/LON2/DLON/H":
            if row is not None:
                cur[row] = rowvals[:nlon]
            row = round((float(ln[2:8]) - la1) / dla)
            rowvals = []
        elif lab == "END OF TEC MAP":
            if row is None:
                raise ValueError(f"{path}: a TEC map with no rows")
            cur[row] = rowvals[:nlon]
            cur[cur == 9999] = np.nan
            maps.append((ep, cur * 10.0**exp))
            in_map = False
        elif lab == "START OF RMS MAP":
            break
        elif in_map and row is not None:
            rowvals += [float(ln[k : k + 5]) for k in range(0, len(ln), 5) if ln[k : k + 5].strip()]
    return maps, (la1, dla, lo1, dlo)


d0 = dt.date.fromisoformat(sys.argv[3])
n = (dt.date.fromisoformat(sys.argv[4]) - d0).days + 1
arr, grid = None, None
for p in sorted(glob.glob(f"{D}/COD0OPS*_GIM.INX.gz")):
    tag = p.split("_")[-4]
    day = dt.date(int(tag[:4]), 1, 1) + dt.timedelta(int(tag[4:7]) - 1)
    try:
        maps, grid = read_ionex(p)
    except Exception as e:
        print("bad", p, e)
        continue
    hourly = {e.hour: m for e, m in maps if e.date() == day and e.minute == 0}
    if len(hourly) != 24:
        continue
    if arr is None:
        arr = np.full((n, 24, *maps[0][1].shape), np.nan, np.float32)
    arr[(day - d0).days] = np.stack([hourly[h] for h in range(24)])
if arr is None:
    raise SystemExit("no day with all 24 hourly maps")
np.save(OUT, arr)
print("stacked", arr.shape, "grid", grid, "days present", int((~np.isnan(arr[:, 0, 0, 0])).sum()))
