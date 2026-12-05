"""Post-hoc checks the cold reads of note.md asked for; none was preregistered. power: detection rate of the frozen
IMERG design for injected downwind changes, from farm-free placebos; robust: coast-matched placebos and distance bands;
wind: geostrophic flow against KNMI station winds; overlap: nearby openings; era5 TEST: rerun with ERA5 850 hPa wind.
Usage: lab.py run offshore-wind-coastal-rain offshore_wind_rain.tests.referee_checks CHECK [TEST]"""

import functools
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from offshore_wind_rain.calibration.coastal_rain_ratio import MIN_SPEED, WIND_BOX
from offshore_wind_rain.tests import dutch_coast_test as coast
from offshore_wind_rain.tests import farm_event_study as event
from offshore_wind_rain.tests import farm_free_control as control
from offshore_wind_rain.tests import imerg_event_study as im
from offshore_wind_rain.tests import radar_event_study as radar
from offshore_wind_rain.tests import sea_event_study as sea

SEED, DRAWS = 20261129, 10_000
INJECT = (0.02, 0.03, 0.05, 0.10, 0.15)
STATIONS = {"252": "K13", "320": "Lichteiland Goeree", "321": "Europlatform", "209": "IJmond", "285": "Huibertgat"}
NEAR_KM = 100.0
RIGHT = 0.8  # share of days the station check finds the geostrophic sector within 45 degrees, its lowest
NEIGHBOUR = {"Horns Rev II", "Rodsand II", "Horns Rev III"}  # an older farm within 40 km ran through both windows
SWITCH = {"Robin Rigg East+Robin Rigg West", "Rodsand II", "Anholt", "Rampion", "Horns Rev III"}  # mid-2014 in window
COAST_KM = 10.0  # a matched placebo footprint lies within this, or half the farm's own, of its distance to the coast
BANDS = ((3.0, 10.0), (10.0, 20.0), (20.0, 40.0))


def _parts(down: np.ndarray, up: np.ndarray, yr: np.ndarray, year: int) -> tuple[float, float]:
    ok = np.isfinite(down) & np.isfinite(up)
    before = ok & (yr >= year - im.SPAN - 1) & (yr <= year - 2)
    after = ok & (yr >= year + 1) & (yr <= year + im.SPAN)
    base = up[before].mean()
    diff = down - up
    return float(100 * (diff[after].mean() - diff[before].mean()) / base), float(100 * down[after].mean() / base)


def power() -> None:
    """Print the pooled change's injected shift, and the share of placebo draws an injection pushes past p 0.05."""
    every = im.farms()
    found = im.events(every)
    water = im.sea()
    farm_dist = im._distance(np.any([f["mask"] for f in every], axis=0))
    wdays, speed, frm = im.wind()
    days, data = im.rain()
    keep = np.isin(days, wdays)
    days, data = days[keep], data[keep]
    idx = np.searchsorted(wdays, days)
    sp, fr = speed[idx], frm[idx]
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    usable = water & (farm_dist >= im.RING_KM[0])
    real, fake, years, names = [], [], [], []
    for name, year, foot in found:
        dist = im._distance(foot)
        ring = (dist >= im.RING_KM[0]) & (dist <= im.RING_KM[1])
        fr0, fc0 = np.nonzero(foot)
        lr, lc = np.nonzero(ring)
        cr, cc = fr0.mean(), fc0.mean()
        ok = usable[lr, lc]
        b = im._bearing(lr, cols=lc, cr=cr, cc=cc)
        real.append(_parts(*im.series(im._cells(data, rows=lr[ok], cols=lc[ok]), b[ok], sp, fr), yr, year))
        pts = []
        for dr in range(-im.NLAT, im.NLAT + 1, im.PLACEBO_STEP):
            for dc in range(-im.NLON, im.NLON + 1, im.PLACEBO_STEP):
                rr, rc = lr + dr, lc + dc
                if rr.min() < 0 or rr.max() >= im.NLAT or rc.min() < 0 or rc.max() >= im.NLON:
                    continue
                if farm_dist[fr0 + dr, fc0 + dc].min() < im.FARM_FREE_KM or not water[fr0 + dr, fc0 + dc].all():
                    continue
                pk = usable[rr, rc]
                if pk.sum() < im.MIN_SEA * ok.sum():
                    continue
                pb = im._bearing(rr, cols=rc, cr=cr + dr, cc=cc + dc)
                pts.append(_parts(*im.series(im._cells(data, rows=rr[pk], cols=rc[pk]), pb[pk], sp, fr), yr, year))
        arr = np.array([p for p in pts if np.all(np.isfinite(p))])
        fake.append(arr)
        years.append(year)
        names.append(name)
        print(f"{name} ({year}): change {real[-1][0]:+.1f}%, slope {real[-1][1]:.0f}% per unit; {len(arr)} placebos")
    rng = np.random.default_rng(SEED)
    picks = [rng.integers(0, len(f), DRAWS) for f in fake]
    null = np.mean([f[p, 0] for f, p in zip(fake, picks, strict=True)], axis=0)
    lo, hi = np.percentile(null, [2.5, 97.5])
    obs = float(np.mean([r[0] for r in real]))
    slope = float(np.mean([r[1] for r in real]))
    print(f"pooled {obs:+.1f}%, placebo band {lo:+.1f} to {hi:+.1f}%; pooled shift per 1% injected {slope / 100:.2f}%")
    picks2 = [rng.integers(0, len(f), DRAWS) for f in fake]
    for k in INJECT:
        for sign in (1, -1):
            sim = np.mean([f[p, 0] + sign * k * f[p, 1] for f, p in zip(fake, picks2, strict=True)], axis=0)
            hit = np.mean([(np.abs(null) >= abs(s)).mean() < 0.05 for s in sim[:2000]])
            shifted = obs + sign * k * slope
            p = float((np.abs(null) >= abs(shifted)).mean())
            print(f"inject {sign * k:+.0%} of downwind rain: detected in {hit:.3f} of placebo draws; "
                  f"real events would read {shifted:+.1f}% (p {p:.3f})")  # fmt: skip
    # The station check puts the geostrophic sector more than 45 degrees off on up to a fifth of days.
    for k in (0.05, 0.06, 0.07):
        for sign in (1, -1):
            sim = np.mean([f[p, 0] + sign * k * RIGHT * f[p, 1] for f, p in zip(fake, picks2, strict=True)], axis=0)
            hit = np.mean([(np.abs(null) >= abs(s)).mean() < 0.05 for s in sim[:2000]])
            print(f"inject {sign * k:+.0%} on the {RIGHT:.0%} of days the sector is right: detected in {hit:.3f}")
    for label, sel in (
        ("openings 2008-2012", [y <= 2012 for y in years]),
        ("openings 2015-2019", [y > 2012 for y in years]),
        ("no farm running within 40 km throughout", [n not in NEIGHBOUR for n in names]),
    ):
        o = np.mean([r[0] for r, s in zip(real, sel, strict=True) if s])
        n = np.mean([f[p, 0] for f, p, s in zip(fake, picks, sel, strict=True) if s], axis=0)
        print(f"{label}: pooled {o:+.1f}%, band {np.percentile(n, 2.5):+.1f} to {np.percentile(n, 97.5):+.1f}%, "
              f"p {(np.abs(n) >= abs(o)).mean():.3f}")  # fmt: skip


def _collect(band: tuple[float, float], *, match: bool) -> tuple[list, list, list, list]:
    every = im.farms()
    found = im.events(every)
    water = im.sea()
    land = ~water
    edge = land & (np.roll(water, 1, 0) | np.roll(water, -1, 0) | np.roll(water, 1, 1) | np.roll(water, -1, 1))
    to_coast = im._distance(edge)
    farm_dist = im._distance(np.any([f["mask"] for f in every], axis=0))
    wdays, speed, frm = im.wind()
    days, data = im.rain()
    keep = np.isin(days, wdays)
    days, data = days[keep], data[keep]
    idx = np.searchsorted(wdays, days)
    sp, fr = speed[idx], frm[idx]
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    usable = water & (farm_dist >= im.RING_KM[0])
    real, fake, names, base = [], [], [], []
    for name, year, foot in found:
        dist = im._distance(foot)
        ring = (dist >= band[0]) & (dist <= band[1])
        fr0, fc0 = np.nonzero(foot)
        lr, lc = np.nonzero(ring)
        cr, cc = fr0.mean(), fc0.mean()
        ok = usable[lr, lc]
        coast_km = to_coast[fr0, fc0].mean()
        b = im._bearing(lr, cols=lc, cr=cr, cc=cc)
        down, up = im.series(im._cells(data, rows=lr[ok], cols=lc[ok]), b[ok], sp, fr)
        real.append(_parts(down, up, yr, year)[0])
        base.append(float(np.nanmean(up[(yr >= year - im.SPAN - 1) & (yr <= year - 2)])))
        pts = []
        for dr in range(-im.NLAT, im.NLAT + 1, im.PLACEBO_STEP):
            for dc in range(-im.NLON, im.NLON + 1, im.PLACEBO_STEP):
                rr, rc = lr + dr, lc + dc
                if rr.min() < 0 or rr.max() >= im.NLAT or rc.min() < 0 or rc.max() >= im.NLON:
                    continue
                if farm_dist[fr0 + dr, fc0 + dc].min() < im.FARM_FREE_KM or not water[fr0 + dr, fc0 + dc].all():
                    continue
                if match and abs(to_coast[fr0 + dr, fc0 + dc].mean() - coast_km) > max(COAST_KM, coast_km / 2):
                    continue
                pk = usable[rr, rc]
                if pk.sum() < im.MIN_SEA * ok.sum():
                    continue
                pb = im._bearing(rr, cols=rc, cr=cr + dr, cc=cc + dc)
                pts.append(_parts(*im.series(im._cells(data, rows=rr[pk], cols=rc[pk]), pb[pk], sp, fr), yr, year)[0])
        fake.append(np.array([v for v in pts if np.isfinite(v)]))
        names.append(name)
        print(f"  {name} ({year}): {band[0]:.0f}-{band[1]:.0f} km, coast {coast_km:.0f} km, change {real[-1]:+.1f}%, "
              f"{len(fake[-1])} placebos", file=sys.stderr)  # fmt: skip
    return real, fake, names, base


def _pool(label: str, *, real: list, fake: list, sel: list[bool], weight: list[float] | None = None) -> None:
    rng = np.random.default_rng(SEED)
    sel = [s and bool(np.isfinite(x)) and len(f) > 0 for s, x, f in zip(sel, real, fake, strict=True)]
    w = np.array([x for x, s in zip(weight or [1.0] * len(real), sel, strict=True) if s])
    r = np.array([x for x, s in zip(real, sel, strict=True) if s])
    f = [x for x, s in zip(fake, sel, strict=True) if s]
    null = np.average([x[rng.integers(0, len(x), DRAWS)] for x in f], axis=0, weights=w)
    o = float(np.average(r, weights=w))
    lo, hi, pv = np.percentile(null, 2.5), np.percentile(null, 97.5), (np.abs(null) >= abs(o)).mean()
    print(f"{label}: pooled {o:+.1f}%, band {lo:+.1f} to {hi:+.1f}%, p {pv:.3f}, {len(r)} events, "
          f"fewest placebos {min(len(x) for x in f)}")  # fmt: skip


def robust() -> None:
    """Print the IMERG test with coast-matched placebos, by the 2014 switch, weighted, and its heterogeneity."""
    for match in (False, True):
        real, fake, names, base = _collect(band=im.RING_KM, match=match)
        tag = "coast-matched placebos" if match else "all placebos"
        everyone = [True] * len(real)
        _pool(f"3-40 km, {tag}", real=real, fake=fake, sel=everyone)
        _pool(f"3-40 km, {tag}, weighted by before-window upwind rain", real=real, fake=fake, sel=everyone, weight=base)
        _pool(
            f"3-40 km, {tag}, TRMM-GPM switch inside the windows",
            real=real,
            fake=fake,
            sel=[n in SWITCH for n in names],
        )
        _pool(f"3-40 km, {tag}, switch outside the windows", real=real, fake=fake, sel=[n not in SWITCH for n in names])
        z = [(x - f.mean()) / f.std() for x, f in zip(real, fake, strict=True)]
        q = float(np.sum((np.array(z) - np.mean(z)) ** 2))
        print(f"3-40 km, {tag}: per-event z {', '.join(f'{v:+.2f}' for v in z)}; spread Q {q:.1f} on {len(z) - 1} df")
    bands()


def bands() -> None:
    """Print the IMERG test with coast-matched placebos in each distance band, over events with cells in the band."""
    for band in BANDS:
        real, fake, _, _ = _collect(band=band, match=True)
        _pool(f"{band[0]:.0f}-{band[1]:.0f} km, coast-matched placebos", real=real, fake=fake, sel=[True] * len(real))


def wind() -> None:
    """Print, per station, the share of days whose surface flow lies within the frozen 45° sector of the geostrophic."""
    wdays, speed, frm = im.wind()
    for stn, name in STATIONS.items():
        rows = [ln.split(",") for ln in Path(f"dl/etmgeg_{stn}.txt").read_text(encoding="latin-1").splitlines()
                if ln.split(",")[0].strip().isdigit()]  # fmt: skip
        d = {np.datetime64(f"{r[1].strip()[:4]}-{r[1].strip()[4:6]}-{r[1].strip()[6:]}"): (r[2].strip(), r[3].strip())
             for r in rows if r[2].strip() and r[3].strip()}  # fmt: skip
        diff = []
        for day, s, f in zip(wdays, speed, frm, strict=True):
            got = d.get(day)
            if got and s > MIN_SPEED and got[0] != "0" and int(got[1]) >= 30:
                diff.append((float(got[0]) - f + 180) % 360 - 180)
        a = np.array(diff)
        if len(a) == 0:
            print(f"{stn} {name}: no overlapping days")
            continue
        print(f"{stn} {name}: {len(a)} days; surface minus geostrophic median {np.median(a):+.0f}°; within 45° "
              f"{np.mean(np.abs(a) <= 45):.3f}; within 45° after removing the median turn "
              f"{np.mean(np.abs(a - np.median(a)) <= 45):.3f}")  # fmt: skip


def overlap() -> None:
    """Print each event's other farm openings within NEAR_KM, inside its before or after window."""
    every = im.farms()
    for name, year, foot in im.events(every):
        near = im._distance(foot)
        names = set(name.split("+"))
        hits = []
        for f in every:
            if f["name"] in names or not f["year"]:
                continue
            km = float(near[f["mask"]].min())
            if km > NEAR_KM:
                continue
            if year - im.SPAN - 1 <= f["year"] <= year - 2:
                hits.append(f"{f['name']} {f['year']} before, {km:.0f} km, {f['mw']:.0f} MW")
            elif year + 1 <= f["year"] <= year + im.SPAN:
                hits.append(f"{f['name']} {f['year']} after, {km:.0f} km, {f['mw']:.0f} MW")
            elif f["year"] < year - im.SPAN - 1:
                hits.append(f"{f['name']} {f['year']} running throughout, {km:.0f} km, {f['mw']:.0f} MW")
        print(f"{name} ({year}): " + ("; ".join(hits) if hits else "none within 100 km"))


@functools.cache
def _era5() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(Path("dl").glob("era5_uv850_*.nc"))
    ds = xr.open_mfdataset(files, engine="h5netcdf", combine="by_coords")
    tname = "valid_time" if "valid_time" in ds.dims else "time"
    daily = ds.sel(WIND_BOX).mean(["latitude", "longitude"]).resample({tname: "1D"}).mean().load()
    u, v = daily["u"].values.ravel(), daily["v"].values.ravel()
    days = daily[tname].values.astype("datetime64[D]")
    print(f"wind: ERA5 850 hPa, {days[0]} to {days[-1]}, {len(days)} days")
    return days, np.hypot(u, v), (np.degrees(np.arctan2(-u, -v)) + 360) % 360


def era5(test: str) -> None:
    """Run one frozen test unchanged except that every wind() call returns ERA5's flow."""
    for mod in (event, im, radar, coast, sea, control):
        mod.wind = _era5  # ty: ignore[invalid-assignment] - a referee patch
    runs = {"imerg": lambda: im.main(check=False), "sea": lambda: sea.main(check=False), "radar": radar.main,
            "coast": coast.run, "event": event.main, "control": control.main}  # fmt: skip
    runs[test]()


if __name__ == "__main__":
    if sys.argv[1] == "era5":
        era5(test=sys.argv[2])
    else:
        {"power": power, "robust": robust, "bands": bands, "wind": wind, "overlap": overlap}[sys.argv[1]]()
