"""Frozen sea event study: EURADCLIM 2 km radar rain 3-40 km downwind minus upwind of a farm footprint, after opening
minus before, for the clean 2018-2020 North Sea openings, against the same footprints moved to farm-free places.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.sea_event_study check | run
(check runs the code on synthetic rain with an injected effect)"""

import json
import sys
from functools import cache

import numpy as np

from offshore_wind_rain.calibration.coastal_rain_ratio import MIN_SPEED
from offshore_wind_rain.sources.euradclim_rain import COLS, FIRST, KEEP_NODATA, LAST, OUT, ROWS, rowcol
from offshore_wind_rain.tests.farm_event_study import wind
from offshore_wind_rain.tests.radar_event_study import _rings

CELL_KM = 2.0
RING_KM = (3.0, 40.0)  # cells nearer than 3 km to any farm polygon are dropped for turbine clutter
SECTOR = 45.0  # half-width, degrees, of the downwind and upwind sectors around the day's flow
FLOW_BIN = 15  # degrees; days are grouped by flow direction so each group shares one pair of sector masks
MIN_VALID = 0.8  # share of a sector's cells a day needs with a value
MIN_COVER = 0.95  # share of all days a placebo ring cell needs with a value; no cell reaches it within 2013 alone
FARM_FREE_KM = 50.0  # a placebo footprint keeps this far from every producing farm
PLACEBO_STEP = 10  # cells (20 km) between candidate placebo shifts, on both grid axes
CLUSTER_KM = 20.0  # an event's footprint: every farm of its year within this distance of the anchor's polygon
CLASH_KM = 40.0  # an event is dropped if a farm that opened from FIRST to the year before lies this near
YEARS = (2018, 2020)  # openings with three before years from 2013 and two after years to 2022
MIN_MW = 150.0
BOX = (-10.0, 12.0, 50.0, 62.0)  # lon and lat bounds of the frozen geostrophic wind's pressure plane
DRAWS, SEED = 10_000, 20261125
INJECT = 0.2  # check: downwind rain after opening multiplied by 1 + INJECT


def rain() -> tuple[np.ndarray, np.ndarray]:
    """Rain days and the crop's hundredths of mm as uint16, KEEP_NODATA where the radar has no value."""
    files = [np.load(OUT / f"{y}{m:02d}.npz") for y in range(FIRST, LAST + 1) for m in range(1, 13)]
    days = np.concatenate([z["days"] for z in files])
    order = np.argsort(days, kind="stable")
    keep = np.r_[True, days[order][1:] != days[order][:-1]]
    return days[order][keep], np.concatenate([z["rain"] for z in files])[order][keep]


def farms() -> list[dict]:
    """Each producing farm's name, year (0 if none), MW, centre and crop polygon mask of 2 km cells."""
    shape = (ROWS.stop - ROWS.start, COLS.stop - COLS.start)
    r, c = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float) + 0.5
    out = []
    with open("dl/windfarmspoly.json") as fh:
        for f in json.load(fh)["features"]:
            p = f["properties"]
            if not str(p["status"]).lower().startswith("prod"):
                continue
            mask, lonlat = np.zeros(shape, dtype=bool), []
            for ring in _rings(f["geometry"]):
                v = np.array(ring, dtype=float)
                lonlat.append(v)
                vr, vc = rowcol(v[:, 1], lon=v[:, 0])
                vr, vc = vr - ROWS.start, vc - COLS.start
                inside = np.zeros(shape, dtype=bool)
                for i in range(len(vr) - 1):
                    cross = (vr[i] > r) != (vr[i + 1] > r)
                    at = vc[i] + (r - vr[i]) * (vc[i + 1] - vc[i]) / (vr[i + 1] - vr[i] + 1e-12)
                    inside ^= cross & (c < at)
                mask |= inside
                ok = (vr >= 0) & (vr < shape[0]) & (vc >= 0) & (vc < shape[1])
                mask[vr[ok].astype(int), vc[ok].astype(int)] = True
            if mask.any():
                v = np.concatenate(lonlat)
                out.append({"name": p["name"], "year": int(p["year"] or 0), "mw": float(p["power_mw"] or 0),
                            "lon": float(v[:, 0].mean()), "lat": float(v[:, 1].mean()), "mask": mask})  # fmt: skip
    return out


def _distance(mask: np.ndarray, *, shape: tuple[int, int]) -> np.ndarray:
    r, c = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    fr, fc = np.nonzero(mask)
    best = np.full(shape, np.inf, dtype=np.float32)
    for i in range(0, len(fr), 64):
        d = np.hypot(r[None] - fr[i : i + 64, None, None], c[None] - fc[i : i + 64, None, None]).min(axis=0)
        best = np.minimum(best, d)
    return best * CELL_KM


def events(every: list[dict]) -> list[tuple[str, int, np.ndarray]]:
    """Each clean event's name, opening year and footprint mask, by the frozen cluster and clash rules."""
    out, used = [], set()
    dist = {f["name"]: _distance(f["mask"], shape=f["mask"].shape) for f in every if YEARS[0] <= f["year"] <= YEARS[1]}
    for f in sorted(every, key=lambda f: (f["year"], f["name"])):
        if f["name"] in used or f["name"] not in dist:
            continue
        if not (BOX[0] <= f["lon"] <= BOX[1] and BOX[2] <= f["lat"] <= BOX[3]):
            continue
        group = [g for g in every if g["year"] == f["year"] and dist[f["name"]][g["mask"]].min() <= CLUSTER_KM]
        used |= {g["name"] for g in group}
        if sum(g["mw"] for g in group) < MIN_MW:
            continue
        foot = np.any([g["mask"] for g in group], axis=0)
        near = _distance(foot, shape=foot.shape)
        if any(FIRST <= g["year"] < f["year"] and near[g["mask"]].min() <= CLASH_KM for g in every):
            continue
        out.append(("+".join(g["name"] for g in group), f["year"], foot))
    return out


@cache
def _lattice() -> tuple[np.ndarray, ...]:
    lat, lon = np.mgrid[48:63:0.05, -12:17:0.05]
    gr, gc = rowcol(lat, lon=lon)
    return lat.ravel(), lon.ravel(), gr.ravel() - ROWS.start, gc.ravel() - COLS.start


def _north(r: float, *, c: float) -> float:
    lat, lon, gr, gc = _lattice()
    i = np.argmin((gr - r) ** 2 + (gc - c) ** 2)
    la, lo = lat[i], lon[i]
    (r0, r1), (c0, c1) = rowcol(np.array([la, la + 0.01]), lon=np.array([lo, lo]))
    return float(np.degrees(np.arctan2(c1 - c0, -(r1 - r0))))


def _near(a: np.ndarray, *, centre: float) -> np.ndarray:
    return np.abs((a - centre + 180) % 360 - 180) <= SECTOR


def series(cells: np.ndarray, bearing: np.ndarray, speed: np.ndarray, frm: np.ndarray) -> tuple[np.ndarray, ...]:
    """Daily downwind and upwind ring means (mm), NaN on a day with too few valid cells or too little flow."""
    down, up = np.full(len(speed), np.nan), np.full(len(speed), np.nan)
    group = np.floor(frm / FLOW_BIN)
    for g in range(360 // FLOW_BIN):
        today = (speed > MIN_SPEED) & (group == g)
        centre = (g + 0.5) * FLOW_BIN
        for out, side in ((down, _near(bearing, centre=(centre + 180) % 360)), (up, _near(bearing, centre=centre))):
            v = cells[today][:, side]
            ok = np.isfinite(v).mean(axis=1) >= MIN_VALID
            out[today] = np.where(ok, np.nanmean(v, axis=1), np.nan)
    return down, up


def change(down: np.ndarray, up: np.ndarray, yr: np.ndarray, year: int) -> float:
    """Percent change, after minus before, of downwind-minus-upwind ring rain over the before upwind mean."""
    ok = np.isfinite(down) & np.isfinite(up)
    before, after = ok & (yr <= year - 2), ok & (yr >= year + 1)
    diff = down - up
    return float(100 * (diff[after].mean() - diff[before].mean()) / up[before].mean())


def _place(ring: tuple[np.ndarray, ...], *, dr: int, dc: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lr, lc, grid_bearing, cr, cc = ring
    return lr + dr, lc + dc, (grid_bearing - _north(r=float(cr + dr), c=float(cc + dc))) % 360


def _cells(rain: np.ndarray, *, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    v = rain[:, rows, cols].astype(np.float32)
    v[v == KEEP_NODATA] = np.nan
    return v / 100


def main(check: bool) -> None:
    """Run the frozen sea event study, or its synthetic check."""
    every = farms()
    found = events(every)
    shape = (ROWS.stop - ROWS.start, COLS.stop - COLS.start)
    farm_dist = _distance(np.any([f["mask"] for f in every], axis=0), shape=shape)
    wdays, speed, frm = wind()
    if check:
        days = np.arange(np.datetime64(f"{FIRST}-01-01"), np.datetime64(f"{LAST + 1}-01-01"))
        gen, data = np.random.default_rng(0), np.empty((len(days), *shape), dtype=np.uint16)
        for i in range(0, len(days), 100):  # half the days dry, the rest 2 mm, in blocks to bound memory
            data[i : i + 100] = gen.integers(0, 2, (len(data[i : i + 100]), *shape), dtype=np.uint16) * 200
    else:
        days, data = rain()
    keep = np.isin(days, wdays)
    days, data = days[keep], data[keep]
    idx = np.searchsorted(wdays, days)
    sp, fr = speed[idx], frm[idx]
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    have = sum((data[i : i + 365] != KEEP_NODATA).sum(axis=0) for i in range(0, len(data), 365))
    covered = have >= MIN_COVER * len(data)
    clear = farm_dist >= RING_KM[0]
    real, placebo = [], []
    for name, year, foot in found:
        fr0, fc0 = np.nonzero(foot)
        pad = int(np.ceil(RING_KM[1] / CELL_KM)) + 1
        top, left = fr0.min() - pad, fc0.min() - pad
        win = (fr0.max() - top + pad + 1, fc0.max() - left + pad + 1)
        local = np.zeros(win, dtype=bool)
        local[fr0 - top, fc0 - left] = True
        dist = _distance(local, shape=win)
        lr, lc = np.nonzero((dist >= RING_KM[0]) & (dist <= RING_KM[1]))
        cr, cc = fr0.mean() - top, fc0.mean() - left
        ring = (lr + top, lc + left, np.degrees(np.arctan2(lc - cc, -(lr - cr))), fr0.mean(), fc0.mean())
        rows, cols, b = _place(ring, dr=0, dc=0)
        ok = clear[rows, cols]
        cells = _cells(data, rows=rows[ok], cols=cols[ok])
        if check:
            down = np.zeros((len(days), int(ok.sum())), dtype=bool)
            for g in range(360 // FLOW_BIN):
                down[np.floor(fr / FLOW_BIN) == g] = _near(b[ok], centre=((g + 0.5) * FLOW_BIN + 180) % 360)
            cells = np.where(down & (yr >= year + 1)[:, None], cells * (1 + INJECT), cells)
        d = change(*series(cells, b[ok], sp, fr), yr, year)
        fakes = []
        for dr in range(-shape[0], shape[0] + 1, PLACEBO_STEP):
            for dc in range(-shape[1], shape[1] + 1, PLACEBO_STEP):
                if not (top + dr >= 0 and top + dr + win[0] <= shape[0]):
                    continue
                if not (left + dc >= 0 and left + dc + win[1] <= shape[1]):
                    continue
                if farm_dist[fr0 + dr, fc0 + dc].min() < FARM_FREE_KM:
                    continue
                rows, cols, pb = _place(ring, dr=dr, dc=dc)
                if not covered[rows, cols].all():
                    continue
                ok = clear[rows, cols]
                fakes.append(change(*series(_cells(data, rows=rows[ok], cols=cols[ok]), pb[ok], sp, fr), yr, year))
        real.append(d)
        placebo.append(np.array(fakes))
        lo, hi = np.percentile(fakes, [2.5, 97.5])
        print(f"{name} ({year}): {int(foot.sum())} footprint cells; change {d:+.1f}%; {len(fakes)} placebo places, "
              f"their 2.5-97.5% {lo:+.1f} to {hi:+.1f}%", flush=True)  # fmt: skip
    rng = np.random.default_rng(SEED)
    null = np.mean([rng.choice(p, DRAWS) for p in placebo], axis=0)
    pooled = float(np.mean(real))
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((np.abs(null) >= abs(pooled)).mean())
    print(f"pooled change {pooled:+.1f}%; placebo 95% band {lo:+.1f} to {hi:+.1f}%; two-sided p {p:.3f}")
    print(f"call: {'CHANGE' if p < 0.05 else 'NO DETECTABLE CHANGE'} (p below 0.05)")


if __name__ == "__main__":
    main(check=sys.argv[1] == "check")
