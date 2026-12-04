"""Run the frozen T8 rotation test (probe.md "Cause battery"): TESS FFI periods and a Mamajek & Hillenbrand 2008 age.

PCA-detrended 1.5 px photometry; a neighbour within 2′ with the period at larger amplitude takes it; field stars within
1 mag, over 2′ off, are controls. Args: CUTOUT_DIR GAIA_DIR RA DEC BV E_BV EBV E_EBV (APASS B−V, TIC reddening)"""

import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.timeseries import LombScargle
from astropy.wcs import WCS

PMIN, PMAX = 0.5, 15.0
AGREE = 0.10
FAP = 1e-3
NEIGHBOUR_DEG = 2 / 60
FIELD_DEG = 5 / 60  # covers the 21-pixel cutout, so every star in it is a candidate control
CONTROL_DMAG = 1.0
NEIGHBOUR_DMAG = 3.0  # fainter neighbours add under 6% of the star's flux to its aperture
AP_PX, BG_PX, PCA_PX = 1.5, 6.0, 3.0
N_PC = 4  # scattered-light modes common to the cutout; a star's own signal stays within PCA_PX of it
GAP_D = 1.0  # each orbit's segment is normalised alone, which damps drifts longer than the 15 d search limit
MH08 = {"a": (0.407, 0.021), "b": (0.325, 0.024), "c": (0.495, 0.010), "n": (0.566, 0.008)}  # MH08 Table 10
YOUNG_MYR = 1000.0
SEED = 20261203


def _photometry(cube: np.ndarray, *, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.indices(cube.shape[1:])
    r = np.hypot(xx - x, yy - y)
    bg = np.nanmedian(cube[:, r >= BG_PX], axis=1)
    pix = np.nan_to_num(cube[:, r > PCA_PX])
    pix = (pix - pix.mean(axis=0)) / np.maximum(pix.std(axis=0), 1e-9)
    modes = np.linalg.svd(pix, full_matrices=False)[0][:, :N_PC]
    return np.nansum(cube[:, r <= AP_PX], axis=1) - bg * (r <= AP_PX).sum(), modes


def _period(t: np.ndarray, *, phot: tuple[np.ndarray, np.ndarray]) -> tuple[float, float, float]:
    f, modes = phot
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > GAP_D)])
    design = np.column_stack([modes] + [(seg == s).astype(float) for s in np.unique(seg)])
    rel = f / np.median(f) - 1
    rel = rel - design @ np.linalg.lstsq(design, rel, rcond=None)[0]
    ls = LombScargle(t, rel)
    freq, power = ls.autopower(minimum_frequency=1 / PMAX, maximum_frequency=1 / PMIN, samples_per_peak=10)
    i = int(np.argmax(power))
    amp = float(np.sqrt(power[i]) * np.std(rel) * math.sqrt(2) * np.median(f))
    return 1 / float(freq[i]), float(ls.false_alarm_probability(power[i])), amp


Star = tuple[int, float, float, float]
Sector = tuple[str, np.ndarray, np.ndarray, WCS]


def _sep(a: Star, *, ra: float, dec: float) -> float:
    return math.hypot((a[1] - ra) * math.cos(math.radians(dec)), a[2] - dec)


def _field(gaia_dir: Path, *, ra: float, dec: float) -> list[Star]:
    out = []
    for p in sorted(gaia_dir.glob("GaiaSource_*.parquet")):
        t = pq.read_table(p, columns=["source_id", "ra", "dec", "phot_g_mean_mag"]).to_pandas()
        near = t[np.hypot((t.ra - ra) * math.cos(math.radians(dec)), t.dec - dec) < FIELD_DEG]
        out += [(int(r.source_id), float(r.ra), float(r.dec), float(r.phot_g_mean_mag)) for r in near.itertuples()]
    return out


def _sectors(cut_dir: Path) -> list[Sector]:
    out = []
    for f in sorted(cut_dir.glob("*_astrocut.fits")):
        with fits.open(f) as h:
            d, wcs = h[1].data, WCS(h[2].header)
            good = (d["QUALITY"] == 0) & np.isfinite(d["TIME"])
            out.append((f.name.split("-")[1], np.asarray(d["TIME"][good]), np.asarray(d["FLUX"][good]), wcs))
    return out


def _rotation(sectors: list[Sector], *, star: Star, field: list[Star], lines: list[str]) -> float | None:
    others = [
        s
        for s in field
        if s[0] != star[0] and _sep(s, ra=star[1], dec=star[2]) < NEIGHBOUR_DEG and s[3] < star[3] + NEIGHBOUR_DMAG
    ]
    lines.append(f"star {star[0]} G {star[3]:.2f}; {len(others)} neighbours within 2′ and {NEIGHBOUR_DMAG} mag")
    peaks = []
    for name, t, cube, wcs in sectors:
        x, y = wcs.all_world2pix(star[1], star[2], 0)
        if not (0 <= x < cube.shape[2] and 0 <= y < cube.shape[1]):
            lines.append(f"  {name}: off the cutout")
            continue
        p, fap, amp = _period(t, phot=_photometry(cube, x=x, y=y))
        shared = []
        for sid, nra, ndec, g in others:
            nx, ny = wcs.all_world2pix(nra, ndec, 0)
            if not (0 <= nx < cube.shape[2] and 0 <= ny < cube.shape[1]):
                continue
            q, qfap, qamp = _period(t, phot=_photometry(cube, x=nx, y=ny))
            if abs(q / p - 1) < AGREE and qfap < FAP and qamp > amp:
                shared.append(f"{sid} (G {g:.1f}, {q:.2f} d, amp {qamp:.0f} > {amp:.0f})")
        ok = fap < FAP and not shared
        lines.append(
            f"  {name}: {len(t)} cadences; peak {p:.3f} d, FAP {fap:.1e}, amp {amp:.0f} e/s"
            f"{'; shared with ' + ', '.join(shared) if shared else ''}{'' if ok else ' → not counted'}"
        )
        if ok:
            peaks.append(p)
    best = max(([q for q in peaks if abs(q / p - 1) < AGREE] for p in peaks), key=len, default=[])
    return float(np.median(best)) if len(best) >= 2 else None


def _age(bv0: float, *, e_bv0: float, period: float) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    k = {n: rng.normal(m, s, 20000) for n, (m, s) in MH08.items()}
    x = rng.normal(bv0, e_bv0, 20000) - k["c"]
    ok = x > 0
    return (period / (k["a"][ok] * x[ok] ** k["b"][ok])) ** (1 / k["n"][ok])


def main() -> None:
    """Print each sector's periods for the star, the field controls' pass rate, the rotation call and the gyro-age."""
    cut_dir, gaia_dir = Path(sys.argv[1]), Path(sys.argv[2])
    ra, dec, bv, e_bv, ebv, e_ebv = map(float, sys.argv[3:9])
    field, sectors = _field(gaia_dir, ra=ra, dec=dec), _sectors(cut_dir)
    star = min(field, key=lambda s: _sep(s, ra=ra, dec=dec))
    lines: list[str] = []
    period = _rotation(sectors, star=star, field=field, lines=lines)
    print("T8 rotation: " + "\n".join(lines))
    controls = [s for s in field if abs(s[3] - star[3]) < CONTROL_DMAG and _sep(s, ra=ra, dec=dec) > NEIGHBOUR_DEG]
    passed = [p for s in controls if (p := _rotation(sectors, star=s, field=field, lines=[])) is not None]
    print(
        f"  field controls (G within {CONTROL_DMAG}, over 2′ off): {len(passed)} of {len(controls)} pass the rule; "
        f"periods {sorted(round(p, 2) for p in passed)}"
    )
    if period is None:
        print(f"  → no period recovered within {AGREE:.0%} in 2 or more sectors; no rotation, no gyro-age")
        return
    bv0, e_bv0 = bv - ebv, math.hypot(e_bv, e_ebv)
    print(f"  → rotation {period:.3f} d; (B−V)0 {bv0:.3f} ± {e_bv0:.3f}, MH08 c {MH08['c'][0]}")
    ages = _age(bv0, e_bv0=e_bv0, period=period)
    if len(ages) < 0.5 * 20000:
        print(f"  → (B−V)0 is bluer than the calibration's c in {1 - len(ages) / 20000:.0%} of draws: no gyro-age")
        return
    lo, mid, hi = np.percentile(ages, [16, 50, 84])
    call = "YOUNG" if mid < YOUNG_MYR else "not young"
    print(f"  → MH08 age {mid:.0f} Myr (16–84%: {lo:.0f}–{hi:.0f}; {len(ages) / 20000:.0%} of draws defined) → {call}")


if __name__ == "__main__":
    main()
