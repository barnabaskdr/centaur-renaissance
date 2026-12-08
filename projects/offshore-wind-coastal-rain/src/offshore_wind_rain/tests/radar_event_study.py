"""Frozen radar event study: RADOLAN rain 3-40 km downwind minus upwind of a farm footprint, after opening minus
before, for the Borkum cluster and Nordergruende, against the same footprints moved to farm-free places in the crop.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.radar_event_study"""

import json

import numpy as np

from offshore_wind_rain.calibration.coastal_rain_ratio import MIN_SPEED
from offshore_wind_rain.sources.radolan_rain import CLUTTER, COLS, NODATA, OUT, ROWS, VALUE, X0, Y0, rowcol
from offshore_wind_rain.tests.farm_event_study import wind

FIRST, LAST = 2006, 2024
RING_KM = (3.0, 40.0)  # cells nearer than 3 km to a farm polygon are dropped for turbine clutter
SECTOR = 45.0  # half-width, degrees, of the downwind and upwind sectors around the day's flow
FLOW_BIN = 15  # degrees; days are grouped by flow direction so each group shares one pair of sector masks
MIN_VALID = 0.8  # share of a sector's cells a day needs with a valid radar value
MIN_COVER = 0.95  # share of 2006-2007 days a placebo ring cell needs with a valid radar value
FARM_FREE_KM = 50.0  # a placebo footprint keeps this far from every producing farm
PLACEBO_STEP = 20  # km between candidate placebo shifts, on both grid axes
DRAWS, SEED = 10_000, 20261124
# event: (anchor farm, opening year, km); its footprint is every producing farm whose centre lies that near the anchor's
EVENTS = {"Borkum cluster": ("Borkum Riffgrund 1", 2015, 40.0), "Nordergruende": ("Nordergründe", 2017, 5.0)}


def radar() -> tuple[np.ndarray, np.ndarray]:
    """Rain day (the day before each 00:50 UTC file) and mm, NaN where flagged no-data or clutter."""
    dates, rain = [], []
    for y in range(FIRST, LAST + 1):
        z = np.load(OUT / f"sf_{y}.npz")
        sf = z["sf"]
        mm = (sf & VALUE).astype(np.float32) / 10
        mm[(sf & (NODATA | CLUTTER)) > 0] = np.nan
        dates.append(np.array([np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}") for d in z["dates"]]) - 1)
        rain.append(mm)
    return np.concatenate(dates), np.concatenate(rain)


def _rings(geom: dict) -> list[list]:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return [p[0] for p in polys]


def farms(shape: tuple[int, int]) -> list[tuple[str, np.ndarray]]:
    """Each producing farm's name and its filled polygon as a crop mask of 1 km cells (ray casting on outer rings)."""
    r, c = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float) + 0.5
    out = []
    with open("dl/windfarmspoly.json") as fh:
        for f in json.load(fh)["features"]:
            p = f["properties"]
            if not str(p["status"]).lower().startswith("prod"):
                continue
            mask = np.zeros(shape, dtype=bool)
            for ring in _rings(f["geometry"]):
                v = np.array(ring, dtype=float)
                vr, vc = rowcol(v[:, 1], lon=v[:, 0])
                vr, vc = vr - ROWS.start, vc - COLS.start
                inside = np.zeros(shape, dtype=bool)
                for i in range(len(vr) - 1):
                    cross = (vr[i] > r) != (vr[i + 1] > r)
                    at = vc[i] + (r - vr[i]) * (vc[i + 1] - vc[i]) / (vr[i + 1] - vr[i] + 1e-12)
                    inside ^= cross & (c < at)
                mask |= inside
                ir, ic = np.clip(vr.astype(int), 0, shape[0] - 1), np.clip(vc.astype(int), 0, shape[1] - 1)
                mask[ir, ic] = True
            if mask.any():
                out.append((p["name"], mask))
    return out


def _distance(mask: np.ndarray) -> np.ndarray:
    r, c = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]].astype(np.float32)
    fr, fc = np.nonzero(mask)
    best = np.full(mask.shape, np.inf, dtype=np.float32)
    for i in range(0, len(fr), 64):
        d = np.hypot(r[None] - fr[i : i + 64, None, None], c[None] - fc[i : i + 64, None, None]).min(axis=0)
        best = np.minimum(best, d)
    return best


def _bearing(mask: np.ndarray) -> np.ndarray:
    r, c = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]].astype(float)
    cr, cc = np.argwhere(mask).mean(axis=0)
    x, y = cc + COLS.start + X0, cr + ROWS.start + Y0
    north = np.degrees(np.arctan2(-x, -y))  # the pole is at national x = 0, y = 0
    return (np.degrees(np.arctan2(c - cc, r - cr)) - north) % 360


def _near(a: np.ndarray, *, centre: float) -> np.ndarray:
    return np.abs((a - centre + 180) % 360 - 180) <= SECTOR


def change(
    rain: np.ndarray,
    days: np.ndarray,
    flow: tuple[np.ndarray, np.ndarray],
    foot: np.ndarray,
    clear: np.ndarray,
    year: int,
) -> float:
    """Percent change, after minus before, of downwind-minus-upwind ring rain (cells in clear) over before upwind."""
    speed, frm = flow
    dist, bearing = _distance(foot), _bearing(foot)
    ring = (dist >= RING_KM[0]) & (dist <= RING_KM[1]) & clear
    cells, b = rain.reshape(len(days), -1)[:, ring.ravel()], bearing[ring]
    down, up = np.full(len(days), np.nan), np.full(len(days), np.nan)
    group = np.floor(frm / FLOW_BIN)
    for g in range(360 // FLOW_BIN):
        today = (speed > MIN_SPEED) & (group == g)
        centre = (g + 0.5) * FLOW_BIN
        for out, side in ((down, _near(b, centre=(centre + 180) % 360)), (up, _near(b, centre=centre))):
            v = cells[today][:, side]
            ok = np.isfinite(v).mean(axis=1) >= MIN_VALID
            out[today] = np.where(ok, np.nanmean(v, axis=1), np.nan)
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    ok = np.isfinite(down) & np.isfinite(up)
    before, after = ok & (yr <= year - 2), ok & (yr >= year + 1)
    diff = down - up
    return float(100 * (diff[after].mean() - diff[before].mean()) / up[before].mean())


def main() -> None:
    """Run the frozen event study on radar rain."""
    days, rain = radar()
    wdays, speed, frm = wind()
    idx = np.searchsorted(wdays, days)
    flow = (speed[idx], frm[idx])
    shape = rain.shape[1:]
    covered = (
        np.isfinite(rain[(days >= np.datetime64("2006-01-01")) & (days < np.datetime64("2008-01-01"))]).mean(axis=0)
        >= MIN_COVER
    )
    all_farms = farms(shape)
    farm_dist = _distance(np.any([m for _, m in all_farms], axis=0))
    real, placebo = [], []
    for name, (anchor, year, km) in EVENTS.items():
        a = np.argwhere(next(m for n, m in all_farms if n == anchor)).mean(axis=0)
        foot = np.any([m for _, m in all_farms if np.hypot(*(np.argwhere(m).mean(axis=0) - a)) <= km], axis=0)
        d = change(rain, days, flow, foot, farm_dist >= RING_KM[0], year)
        fr, fc = np.nonzero(foot)
        fakes = []
        for dr in range(-shape[0], shape[0] + 1, PLACEBO_STEP):
            for dc in range(-shape[1], shape[1] + 1, PLACEBO_STEP):
                mr, mc = fr + dr, fc + dc
                if mr.min() < RING_KM[1] or mc.min() < RING_KM[1]:
                    continue
                if mr.max() >= shape[0] - RING_KM[1] or mc.max() >= shape[1] - RING_KM[1]:
                    continue
                moved = np.zeros(shape, dtype=bool)
                moved[mr, mc] = True
                if farm_dist[moved].min() < FARM_FREE_KM:
                    continue
                dist = _distance(moved)
                if not covered[dist <= RING_KM[1]].all():
                    continue
                fakes.append(change(rain, days, flow, moved, farm_dist >= RING_KM[0], year))
        real.append(d)
        placebo.append(np.array(fakes))
        print(f"{name} ({year}): {int(foot.sum())} footprint cells; change {d:+.1f}%; {len(fakes)} placebo places, "
              f"their 2.5-97.5% {np.percentile(fakes, 2.5):+.1f} to {np.percentile(fakes, 97.5):+.1f}%")  # fmt: skip
    rng = np.random.default_rng(SEED)
    null = np.mean([rng.choice(p, DRAWS) for p in placebo], axis=0)
    pooled = float(np.mean(real))
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((np.abs(null) >= abs(pooled)).mean())
    print(f"pooled change {pooled:+.1f}%; placebo 95% band {lo:+.1f} to {hi:+.1f}%; two-sided p {p:.3f}")
    print(f"call: {'CHANGE' if p < 0.05 else 'NO DETECTABLE CHANGE'} (p below 0.05)")


if __name__ == "__main__":
    main()
