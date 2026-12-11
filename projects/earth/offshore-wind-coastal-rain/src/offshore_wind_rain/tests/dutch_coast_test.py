"""Frozen Dutch coast test: KNMI 1 km land rain 3-40 km from a farm minus far-inland rain, onshore minus offshore flow
days, after opening minus before, for three dated Dutch farm events, against year-label permutations.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.dutch_coast_test stream | run
(stream needs KNMI_KEY, the platform's anonymous key)"""

import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import h5py
import numpy as np

from offshore_wind_rain.calibration.coastal_rain_ratio import MIN_SPEED
from offshore_wind_rain.tests.farm_event_study import _vertices, wind

KNMI = Path("dl/knmi")
FILE = re.compile(r"RADNL_CLIM____MFBSNL25_24H_\w+_\d{4}\.zip")
LISTING = "https://api.dataplatform.knmi.nl/open-data/v1/datasets/rad_nl25_rac_mfbs_24h/versions/2.0/files"
FIRST, LAST = 2008, 2025  # KNMI climatology starts 2008; the E-OBS pressure behind the flow ends 2025
NODATA = 65535
A_KM, B_KM, LAT_TS = 6378.137, 6356.752, 60.0  # the file's own proj4: north-polar stereographic, lon_0 0
ROW_OFFSET = 3650.0
RING_KM = (3.0, 40.0)  # treatment: land cells this far from the event footprint, in grid km
CONTROL_KM = 60.0  # control: land cells at least this far from every producing farm
SECTOR = 45.0  # half-width, degrees, of the onshore and offshore flow sectors
MIN_VALID = 0.8  # share of treatment and of control cells a day needs with a value
DRAWS, SEED = 10_000, 20261125
# event: (anchor farm, opening year, km); footprint: every farm of that year with its centre that near the anchor's
EVENTS = {
    "Borssele": ("Borssele I", 2020, 20.0),
    "Luchterduinen": ("WP Q10 / Eneco Luchterduinen", 2015, 5.0),
    "Hollandse Kust Noord": ("Hollandse Kust (Noord)", 2023, 5.0),
}


def grid(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Projected x, y in km (Snyder's ellipsoidal polar stereographic with a standard parallel)."""
    e = np.sqrt(1 - (B_KM / A_KM) ** 2)

    def t(phi: np.ndarray) -> np.ndarray:
        s = np.sin(phi)
        return np.tan(np.pi / 4 - phi / 2) / ((1 - e * s) / (1 + e * s)) ** (e / 2)

    pc = np.radians(LAT_TS)
    mc = np.cos(pc) / np.sqrt(1 - (e * np.sin(pc)) ** 2)
    rho = A_KM * mc * t(np.radians(lat)) / t(pc)
    return rho * np.sin(np.radians(lon)), -rho * np.cos(np.radians(lon))


def _names() -> list[str]:
    req = urllib.request.Request(f"{LISTING}?maxKeys=50", headers={"Authorization": os.environ["KNMI_KEY"]})
    for attempt in range(40):  # the anonymous key is shared, so its rate limit can last many minutes
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return [f["filename"] for f in json.loads(r.read())["files"] if FILE.fullmatch(f["filename"])]
        except urllib.error.HTTPError as err:
            if err.code != 429 or attempt == 39:
                raise
            time.sleep(60)
    return []


def stream() -> None:
    """Fetch each year's KNMI daily radar into dl/knmi/days_YEAR.npz."""
    names = _names()
    for y in range(FIRST, LAST + 1):
        out = KNMI / f"days_{y}.npz"
        if out.exists():
            continue
        name = next(n for n in names if f"_{y + 1}0101T000000_" in n)
        if not (KNMI / name).exists():
            subprocess.run(["sh", "src/offshore_wind_rain/sources/knmi_radar_fetch.sh", name], check=True)
        days, rain = [], []
        with zipfile.ZipFile(KNMI / name) as z:
            for n in sorted(z.namelist()):
                if m := re.search(rf"_({y}\d{{4}})2400_NL\.h5$", n):
                    with h5py.File(io.BytesIO(z.read(n))) as f:
                        rain.append(f["image1/image_data"][:])
                    days.append(np.datetime64(f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}"))
        np.savez_compressed(out, days=np.array(days), rain=np.stack(rain))
        (KNMI / name).unlink()
        print(f"✅ {y}: {len(days)} days", flush=True)


def radar() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rain days, the land mask (cells with a value on MIN_VALID of all days) and its cells' mm, NaN where missing."""
    files = [np.load(KNMI / f"days_{y}.npz") for y in range(FIRST, LAST + 1)]
    have = sum((z["rain"] != NODATA).sum(axis=0) for z in files)
    days = np.concatenate([z["days"] for z in files])
    land = have >= MIN_VALID * len(days)
    cells = np.concatenate([z["rain"][:, land] for z in files]).astype(np.float32)
    cells[cells == NODATA] = np.nan
    return days, land, cells * 0.01


def farms() -> list[tuple[str, int, np.ndarray]]:
    """Each producing farm's name, year (0 if none) and polygon vertices as grid km."""
    out = []
    with open("dl/windfarmspoly.json") as fh:
        for f in json.load(fh)["features"]:
            p = f["properties"]
            if str(p["status"]).lower().startswith("prod"):
                v = np.array(_vertices(f["geometry"]["coordinates"]), dtype=float)
                out.append((p["name"], int(p["year"] or 0), np.column_stack(grid(v[:, 0], v[:, 1]))))
    return out


def _near(xy: np.ndarray, *, pts: np.ndarray) -> np.ndarray:
    return np.min([np.hypot(*(xy - p).T) for p in pts], axis=0)


def _bearing(frm: np.ndarray, *, to: np.ndarray) -> float:
    g = np.degrees(np.arctan2(*(to - frm)))
    return float((g - np.degrees(np.arctan2(-frm[0], -frm[1]))) % 360)


def _in(frm: np.ndarray, *, centre: float) -> np.ndarray:
    return np.abs((frm - centre + 180) % 360 - 180) <= SECTOR


def change(series: np.ndarray, on: np.ndarray, off: np.ndarray, after: np.ndarray, base: float) -> float:
    """Percent change, after minus before, of onshore-minus-offshore mean treatment-minus-control rain."""
    m = [np.nanmean(series[w & a]) for a in (after, ~after) for w in (on, off)]
    return float(100 * ((m[0] - m[1]) - (m[2] - m[3])) / base)


def run() -> None:
    """Run the Dutch coast test on the fetched radar days."""
    days, land, cells = radar()
    wdays, speed, frm = wind()
    keep = np.isin(days, wdays)
    days, cells = days[keep], cells[keep]
    idx = np.searchsorted(wdays, days)
    sp, fr = speed[idx], frm[idx]
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    r, c = np.nonzero(land)
    xy = np.column_stack([c + 0.5, -(r + 0.5) - ROW_OFFSET])
    every = farms()
    control = _near(xy, pts=np.concatenate([v for _, _, v in every])) >= CONTROL_KM
    cs = np.where(
        np.isfinite(cells[:, control]).mean(axis=1) >= MIN_VALID, np.nanmean(cells[:, control], axis=1), np.nan
    )
    rng = np.random.default_rng(SEED)
    real, null = [], []
    for name, (anchor, year, km) in EVENTS.items():
        a = next(v for n, _, v in every if n == anchor).mean(axis=0)
        foot = np.concatenate([v for _, y, v in every if y == year and np.hypot(*(v.mean(axis=0) - a)) <= km])
        d = _near(xy, pts=foot)
        ring = (d >= RING_KM[0]) & (d <= RING_KM[1])
        t = cells[:, ring]
        ts = np.where(np.isfinite(t).mean(axis=1) >= MIN_VALID, np.nanmean(t, axis=1), np.nan)
        series = ts - cs
        b = _bearing(xy[ring].mean(axis=0), to=foot.mean(axis=0))
        on, off = (sp > MIN_SPEED) & _in(fr, centre=b), (sp > MIN_SPEED) & _in(fr, centre=(b + 180) % 360)
        use = np.isfinite(series) & ((yr <= year - 2) | (yr >= year + 1))
        after = yr >= year + 1
        base = float(np.nanmean(ts[use & on & ~after]))
        dd = change(series[use], on[use], off[use], after[use], base)
        years = np.unique(yr[use])
        n_after = int((years >= year + 1).sum())
        perm = np.empty(DRAWS)
        for i in range(DRAWS):
            fake = np.isin(yr[use], rng.choice(years, n_after, replace=False))
            perm[i] = change(series[use], on[use], off[use], fake, base)
        real.append(dd)
        null.append(perm)
        print(f"{name} ({year}): {int(ring.sum())} ring cells, flow toward coast from {b:.0f}°, onshore days "
              f"{int((use & on).sum())}, offshore {int((use & off).sum())}; change {dd:+.1f}% of before onshore ring "
              f"rain; permutation 2.5-97.5% {np.percentile(perm, 2.5):+.1f} to "
              f"{np.percentile(perm, 97.5):+.1f}%")  # fmt: skip
    print(f"{int(control.sum())} control cells, {int(land.sum())} land cells")
    pooled, pnull = float(np.mean(real)), np.mean(null, axis=0)
    lo, hi = np.percentile(pnull, [2.5, 97.5])
    p = float((np.abs(pnull) >= abs(pooled)).mean())
    print(f"pooled change {pooled:+.1f}%; permutation 95% band {lo:+.1f} to {hi:+.1f}%; two-sided p {p:.3f}")
    print(f"call: {'CHANGE' if p < 0.05 else 'NO DETECTABLE CHANGE'} (p below 0.05)")


if __name__ == "__main__":
    stream() if sys.argv[1] == "stream" else run()
