"""Fetch Rijkswaterstaat's national Sentinel-1 InSAR points (CC0, 2015-2020, processed apart from EGMS) within 3.2 km
of each Dutch flag in out/flag_vetting.csv: every map sheet touching a flag's reach, per track, reduced to the points
in reach with their position, vertical line-of-sight share and linear rate, into dl/rws/<track>.parquet.
Run from the probe folder; needs dl/rws/topbladen_index.shp and .dbf from the site's topbladen_index.zip."""

import io
import struct
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from heritage_subsidence.validation.nap_levelling_fetch import REACH_M

BASE = "https://downloads.rijkswaterstaatdata.nl/insar_bodembeweging/topbladen/NLNAT_SE1_IW_{t}_tiled/{sheet}.csv"
TRACKS = (
    "ASC_t_015_20150323_20200630", "ASC_t_088_20150503_20200629", "ASC_t_161_20150402_20200628",
    "DSC_t_037_20151120_20200626", "DSC_t_110_20150505_20200625", "DSC_t_139_20150119_20200627",
)  # fmt: skip
KEEP = ["x_rd", "y_rd", "los_u", "vel_los_1", "coh_tmp"]  # vel_los_1 is the LOS linear rate, mm/yr
OUT = Path("dl/rws")


# The sheet index's .shp polygon records open with a little-endian bbox; .dbf holds BLADNR, the sheet name.
def _sheets() -> pd.DataFrame:
    shp, dbf = (OUT / "topbladen_index.shp").read_bytes(), (OUT / "topbladen_index.dbf").read_bytes()
    n, head, rec = struct.unpack("<IHH", dbf[4:12])
    fields, i = [], 32
    while dbf[i] != 0x0D:
        fields.append((dbf[i : i + 11].split(b"\0")[0].decode(), dbf[i + 16]))
        i += 32
    off = sum(w for _, w in fields[:3]) + 1
    names = [dbf[head + k * rec + off : head + k * rec + off + fields[3][1]].decode().strip() for k in range(n)]
    boxes, p = [], 100
    while p < len(shp):
        length = struct.unpack(">i", shp[p + 4 : p + 8])[0] * 2
        boxes.append(struct.unpack("<4d", shp[p + 12 : p + 44]))
        p += 8 + length
    return (
        pd.DataFrame(dict(zip(("x0", "y0", "x1", "y1"), np.array(boxes).T, strict=True)))
        .assign(sheet=np.array(names))
        .query("sheet != ''")
    )


def _get(url: str) -> bytes | None:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=600) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            time.sleep(10 * (attempt + 1))
        except OSError:
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"kept failing: {url}")


def _sheet(*, url: str, fx: np.ndarray, fy: np.ndarray) -> pd.DataFrame | None:
    raw = _get(url)
    if raw is None:
        return None
    d = pd.read_csv(io.BytesIO(raw))[KEEP]
    near = np.zeros(len(d), dtype=bool)
    for x, y in zip(fx, fy, strict=True):
        near |= np.hypot(d["x_rd"].to_numpy() - x, d["y_rd"].to_numpy() - y) <= REACH_M
    return d[near]


def main() -> None:
    """Fetch and reduce every needed sheet of every track."""
    f = pd.read_csv("out/flag_vetting.csv").query("country == 'nl'")
    fx, fy = Transformer.from_crs(4326, 28992, always_xy=True).transform(f["lon"].to_numpy(), f["lat"].to_numpy())
    s = _sheets()
    hit = np.zeros(len(s), dtype=bool)
    for x, y in zip(fx, fy, strict=True):
        hit |= (s["x0"] <= x + REACH_M) & (s["x1"] >= x - REACH_M) & (s["y0"] <= y + REACH_M) & (s["y1"] >= y - REACH_M)
    sheets = sorted(s.loc[hit, "sheet"])
    print(f"{len(sheets)} sheets per track")
    for track in TRACKS:
        dest = OUT / f"{track}.parquet"
        if dest.exists():
            continue
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(lambda sh, tr=track: _sheet(url=BASE.format(t=tr, sheet=sh), fx=fx, fy=fy), sheets))
        out = pd.concat([p for p in parts if p is not None], ignore_index=True)
        out.to_parquet(dest, index=False)
        missing = sum(p is None for p in parts)
        print(
            f"{track}: {len(out)} points from {len(parts) - missing} sheets ({missing} absent) in {time.time() - t0:.0f} s"
        )


if __name__ == "__main__":
    main()
