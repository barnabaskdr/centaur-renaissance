"""Run the frozen F2 spots-or-pulsation test (cause.md "Follow-up tests") on the TESS cutouts T8 read.

T8's photometry and detrending; per sector a sinusoid at the sector's peak period in each half, then the fundamental and
two harmonics removed and further peaks counted. Args: CUTOUT_DIR GAIA_DIR RA DEC [--controls-only]"""

import math
import sys
from pathlib import Path

import numpy as np
from astropy.timeseries import LombScargle

from neowise_collisions.cause_battery.tess_rotation import (
    CONTROL_DMAG,
    GAP_D,
    NEIGHBOUR_DEG,
    PMAX,
    PMIN,
    Sector,
    Star,
    _field,
    _photometry,
    _sectors,
    _sep,
)

FAP = 1e-3
EXTRA_PMIN, EXTRA_PMAX = 0.3, 5.0
EXTRA_FRAC = 0.2
HARMONIC_TOL = 0.05
MAX_EXTRA = 5
AMP_SPREAD = 0.3
PHASE_DRIFT = 0.1
NSIG = 3.0


def _detrended(t: np.ndarray, *, phot: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    f, modes = phot
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > GAP_D)])
    design = np.column_stack([modes] + [(seg == s).astype(float) for s in np.unique(seg)])
    rel = f / np.median(f) - 1
    return rel - design @ np.linalg.lstsq(design, rel, rcond=None)[0]


def _sine(t: np.ndarray, *, y: np.ndarray, freqs: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = [np.ones_like(t)] + [g(2 * math.pi * fr * t) for fr in freqs for g in (np.cos, np.sin)]
    x = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    cov = np.linalg.inv(x.T @ x) * resid.var(ddof=x.shape[1])
    return coef, cov, resid


def _amp_phase(coef: np.ndarray, cov: np.ndarray, k: int) -> tuple[float, float, float, float]:
    a, b = coef[1 + 2 * k], coef[2 + 2 * k]
    sa, sb = cov[1 + 2 * k, 1 + 2 * k], cov[2 + 2 * k, 2 + 2 * k]
    amp = math.hypot(a, b)
    e_amp = math.sqrt((a * a * sa + b * b * sb) / amp**2)
    phase = math.atan2(b, a) / (2 * math.pi)
    return amp, e_amp, phase, e_amp / amp / (2 * math.pi)


def _sector(t: np.ndarray, *, rel: np.ndarray) -> dict:
    ls = LombScargle(t, rel)
    freq, power = ls.autopower(minimum_frequency=1 / PMAX, maximum_frequency=1 / PMIN, samples_per_peak=10)
    f0 = float(freq[int(np.argmax(power))])
    fap = float(ls.false_alarm_probability(power.max()))
    coef, cov, resid = _sine(t, y=rel, freqs=[f0, 2 * f0, 3 * f0])
    amp, e_amp, *_ = _amp_phase(coef, cov, 0)
    half = t < np.median(t)
    ph = [_amp_phase(*_sine(t[m], y=rel[m], freqs=[f0])[:2], 0) for m in (half, ~half)]
    drift = (ph[1][2] - ph[0][2] + 0.5) % 1 - 0.5
    e_drift = math.hypot(ph[0][3], ph[1][3])
    extra, freqs = [], [f0, 2 * f0, 3 * f0]
    for _ in range(MAX_EXTRA):
        ls2 = LombScargle(t, resid)
        fr, pw = ls2.autopower(minimum_frequency=1 / EXTRA_PMAX, maximum_frequency=1 / EXTRA_PMIN, samples_per_peak=10)
        f1 = float(fr[int(np.argmax(pw))])
        if ls2.false_alarm_probability(pw.max()) >= FAP:
            break
        freqs.append(f1)
        c2, v2, resid = _sine(t, y=rel, freqs=freqs)
        a1 = _amp_phase(c2, v2, len(freqs) - 1)[0]
        harmonic = any(abs(f1 / (k * f0) - 1) < HARMONIC_TOL for k in (1, 2, 3))
        if a1 >= EXTRA_FRAC * amp and not harmonic:
            extra.append((1 / f1, a1 / amp))
    return {
        "p": 1 / f0,
        "fap": fap,
        "amp": amp,
        "e_amp": e_amp,
        "halves": ph,
        "drift": drift,
        "e_drift": e_drift,
        "extra": extra,
    }


def _call(rows: list[dict]) -> str:
    multi = sum(bool(r["extra"]) for r in rows) >= 2
    amps = sorted(rows, key=lambda r: r["amp"])
    lo, hi = amps[0], amps[-1]
    spread = hi["amp"] - lo["amp"]
    amp_var = spread > AMP_SPREAD * np.mean([r["amp"] for r in rows]) and spread > NSIG * math.hypot(
        lo["e_amp"], hi["e_amp"]
    )
    drift = any(abs(r["drift"]) > PHASE_DRIFT and abs(r["drift"]) > NSIG * r["e_drift"] for r in rows)
    if not multi and (amp_var or drift):
        return "SPOTS"
    if multi and spread <= AMP_SPREAD * np.mean([r["amp"] for r in rows]):
        return "PULSATION-LIKE"
    return "MULTIPERIODIC, amplitude varies; undecided" if multi else "undecided"


def _run(sectors: list[Sector], *, star: Star, verbose: bool) -> str:
    rows = []
    for name, t, cube, wcs in sectors:
        x, y = wcs.all_world2pix(star[1], star[2], 0)
        if not (0 <= x < cube.shape[2] and 0 <= y < cube.shape[1]):
            continue
        r = _sector(t, rel=_detrended(t, phot=_photometry(cube, x=x, y=y)))
        rows.append(r)
        if verbose:
            (a0, e0, p0, ep0), (a1, e1, p1, ep1) = r["halves"]
            extra = ", ".join(f"{p:.3f} d at {f:.2f}" for p, f in r["extra"]) or "none"
            print(
                f"  {name}: P {r['p']:.3f} d (FAP {r['fap']:.1e}); amp {r['amp'] * 1e3:.2f} ± {r['e_amp'] * 1e3:.2f} ppt; "
                f"halves {a0 * 1e3:.2f} ± {e0 * 1e3:.2f} and {a1 * 1e3:.2f} ± {e1 * 1e3:.2f} ppt, "
                f"phase drift {r['drift']:+.3f} ± {r['e_drift']:.3f} cycle; extra peaks ≥{EXTRA_FRAC:.0%}: {extra}"
            )
    return _call(rows) if len(rows) >= 2 else "under 2 sectors; untestable"


def main() -> None:
    """Print each sector's amplitude, half-sector phases and extra peaks, then the call; controls first."""
    cut_dir, gaia_dir = Path(sys.argv[1]), Path(sys.argv[2])
    ra, dec = float(sys.argv[3]), float(sys.argv[4])
    field, sectors = _field(gaia_dir, ra=ra, dec=dec), _sectors(cut_dir)
    star = min(field, key=lambda s: _sep(s, ra=ra, dec=dec))
    controls = [s for s in field if abs(s[3] - star[3]) < CONTROL_DMAG and _sep(s, ra=ra, dec=dec) > NEIGHBOUR_DEG]
    calls = [_run(sectors, star=s, verbose=False) for s in controls]
    print(f"F2 field controls (G within {CONTROL_DMAG}, over 2′ off): {len(controls)}")
    for c in sorted(set(calls)):
        print(f"  {c}: {calls.count(c)}")
    if "--controls-only" in sys.argv:
        return
    print(f"F2 star {star[0]} G {star[3]:.2f}:")
    print(f"  → {_run(sectors, star=star, verbose=True)}")


if __name__ == "__main__":
    main()
