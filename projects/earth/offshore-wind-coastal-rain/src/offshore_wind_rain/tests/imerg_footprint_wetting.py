"""Frozen IMERG footprint wetting test: daily rain over the sea cells within 3 km of a farm footprint minus the upwind
3-40 km ring, four years after opening minus four years before, for the IMERG study's eight events, against placebos.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.imerg_footprint_wetting check | run
(check runs the test on synthetic rain with footprint rain after opening raised by INJECT)"""

import sys

import numpy as np

from offshore_wind_rain.calibration.coastal_rain_ratio import MIN_SPEED
from offshore_wind_rain.tests.farm_event_study import wind
from offshore_wind_rain.tests.imerg_event_study import (
    FARM_FREE_KM,
    FIRST,
    FLOW_BIN,
    LAST,
    MIN_SEA,
    MIN_VALID,
    NLAT,
    NLON,
    PLACEBO_STEP,
    RING_KM,
    SPAN,
    _bearing,
    _cells,
    _distance,
    _near,
    events,
    farms,
    rain,
    sea,
)

FOOT_KM = 3.0  # footprint cells: sea cell centres within this distance of the event's farm polygons
DRAWS, SEED = 10_000, 20261207
INJECT = 0.2


def series(foot: np.ndarray, ring: np.ndarray, bearing: np.ndarray, speed: np.ndarray, frm: np.ndarray) -> tuple:
    """Daily footprint and upwind ring means (mm), NaN on a day with too few valid cells or too little flow."""
    over, up = np.full(len(speed), np.nan), np.full(len(speed), np.nan)
    fok = np.isfinite(foot).mean(axis=1) >= MIN_VALID
    fmean = np.where(fok, np.nanmean(foot, axis=1), np.nan)
    group = np.floor(frm / FLOW_BIN)
    for g in range(360 // FLOW_BIN):
        today = (speed > MIN_SPEED) & (group == g)
        side = _near(bearing, centre=(g + 0.5) * FLOW_BIN)
        if not side.any():
            continue
        v = ring[today][:, side]
        ok = np.isfinite(v).mean(axis=1) >= MIN_VALID
        up[today] = np.where(ok, np.nanmean(v, axis=1), np.nan)
        over[today] = fmean[today]
    return over, up


def change(over: np.ndarray, up: np.ndarray, yr: np.ndarray, year: int) -> float:
    """Percent change, after minus before, of footprint-minus-upwind rain over the before upwind mean."""
    ok = np.isfinite(over) & np.isfinite(up)
    before = ok & (yr >= year - SPAN - 1) & (yr <= year - 2)
    after = ok & (yr >= year + 1) & (yr <= year + SPAN)
    diff = over - up
    return float(100 * (diff[after].mean() - diff[before].mean()) / up[before].mean())


def main(check: bool) -> None:
    """Run the frozen footprint wetting test on IMERG rain."""
    every = farms()
    found = events(every)
    water = sea()
    farm_dist = _distance(np.any([f["mask"] for f in every], axis=0))
    wdays, speed, frm = wind()
    if check:
        days = np.arange(np.datetime64(f"{FIRST}-01-01"), np.datetime64(f"{LAST + 1}-01-01"))
        gen = np.random.default_rng(0)
        data = (gen.integers(0, 2, (len(days), NLAT, NLON), dtype=np.uint16) * 200).astype(np.uint16)
    else:
        days, data = rain()
    keep = np.isin(days, wdays)
    days, data = days[keep], data[keep]
    idx = np.searchsorted(wdays, days)
    sp, fr = speed[idx], frm[idx]
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    usable = water & (farm_dist >= RING_KM[0])
    real, placebo = [], []
    for name, year, foot in found:
        dist = _distance(foot)
        fmask = water & (dist <= FOOT_KM)
        ring = (dist >= RING_KM[0]) & (dist <= RING_KM[1])
        fr0, fc0 = np.nonzero(foot)
        mr, mc = np.nonzero(fmask)
        lr, lc = np.nonzero(ring)
        cr, cc = fr0.mean(), fc0.mean()
        ok = usable[lr, lc]
        b = _bearing(lr, cols=lc, cr=cr, cc=cc)
        fcells = _cells(data, rows=mr, cols=mc)
        if check:
            fcells = np.where((yr >= year + 1)[:, None], fcells * (1 + INJECT), fcells)
        d = change(*series(fcells, _cells(data, rows=lr[ok], cols=lc[ok]), b[ok], sp, fr), yr, year)
        fakes = []
        for dr in range(-NLAT, NLAT + 1, PLACEBO_STEP):
            for dc in range(-NLON, NLON + 1, PLACEBO_STEP):
                rr, rc = lr + dr, lc + dc
                if rr.min() < 0 or rr.max() >= NLAT or rc.min() < 0 or rc.max() >= NLON:
                    continue
                if farm_dist[fr0 + dr, fc0 + dc].min() < FARM_FREE_KM or not water[fr0 + dr, fc0 + dc].all():
                    continue
                if not water[mr + dr, mc + dc].all():
                    continue
                pk = usable[rr, rc]
                if pk.sum() < MIN_SEA * ok.sum():
                    continue
                pb = _bearing(rr, cols=rc, cr=cr + dr, cc=cc + dc)
                pf = _cells(data, rows=mr + dr, cols=mc + dc)
                fakes.append(change(*series(pf, _cells(data, rows=rr[pk], cols=rc[pk]), pb[pk], sp, fr), yr, year))
        fakes = [x for x in fakes if np.isfinite(x)]
        real.append(d)
        placebo.append(np.array(fakes))
        lo, hi = np.percentile(fakes, [2.5, 97.5])
        print(f"{name} ({year}): {len(mr)} footprint cells, {int(ok.sum())} sea ring cells; change {d:+.1f}%; "
              f"{len(fakes)} placebo places, their 2.5-97.5% {lo:+.1f} to {hi:+.1f}%", flush=True)  # fmt: skip
    rng = np.random.default_rng(SEED)
    null = np.mean([rng.choice(p, DRAWS) for p in placebo], axis=0)
    pooled = float(np.mean(real))
    lo, hi = np.percentile(null, [2.5, 97.5])
    p = float((np.abs(null) >= abs(pooled)).mean())
    print(
        f"{len(real)} events; pooled change {pooled:+.1f}%; placebo 95% band {lo:+.1f} to {hi:+.1f}%; two-sided p {p:.3f}"
    )
    call = "NO DETECTABLE CHANGE" if p >= 0.05 else ("WETTING" if pooled > 0 else "DRYING")
    print(f"call: {call} (p below 0.05)")


if __name__ == "__main__":
    {"check": lambda: main(check=True), "run": lambda: main(check=False)}[sys.argv[1]]()
