"""Acoustic holography with an empirical Green's function: the quiet disk-centre centre-to-ring cross-covariance, per
band and ring, is the time-reversed propagator, and correlating each pupil ring with it focuses egression at every
pixel. Power is normalised per pixel by its pre-onset mean, as egression-power snapshots are. Method development.
Usage: acoustic_holography.py FRAMES_DIR KEYS_JSON LON_W LAT ONSET_TAI[,ONSET_TAI…] OUT_DIR [KERNEL_DIR]"""

import glob
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve, hilbert

from sunquake_census.method.time_distance_egression import CADENCE, MM_PER_DEG, STEP_DEG, _keys, _trec, patch

N, QUIET_N = 360, 700  # flare patch and quiet disk-centre patch, px a side
BANDS = {"3-5": (3e-3, 5e-3), "5-7": (5e-3, 7e-3)}
RINGS = np.arange(15.0, 45.0, 2.0)  # pupil annulus inner radii, Mm; each 2 Mm wide
HALF = 130  # ring kernel half-width, px: 47 Mm, past the outer ring
MAX_LAG = 50  # frames, 37.5 min: past the 45 Mm arrival (about 43 frames); the focus reads this far ahead
SITE_MM = 10.0
SMOOTH_MM = 5.0  # Gaussian sigma on the per-pixel baseline: about 20 pre-onset frames alone are too few


def band(cube: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Remove a plane per frame and the temporal mean, then apply a Gaussian band-pass."""
    yy, xx = np.indices(cube.shape[1:])
    a = np.stack([np.ones(yy.size), yy.ravel(), xx.ravel()], axis=1)
    coef = np.linalg.lstsq(a, cube.reshape(len(cube), -1).T, rcond=None)[0]
    c = cube - (a @ coef).T.reshape(cube.shape)
    c -= c.mean(axis=0)
    f = np.fft.rfftfreq(len(c), CADENCE)
    w = np.exp(-0.5 * ((f - (lo + hi) / 2) / ((hi - lo) / 2)) ** 2)
    return np.fft.irfft(np.fft.rfft(c, axis=0) * w[:, None, None], n=len(c), axis=0).astype(np.float32)


def ring(cube: np.ndarray, *, r0: float) -> np.ndarray:
    """Annulus mean of width 2 Mm and inner radius r0 around every pixel, per frame."""
    yy, xx = np.indices((2 * HALF + 1, 2 * HALF + 1)) - HALF
    r = np.hypot(yy, xx) * STEP_DEG * MM_PER_DEG
    k = ((r >= r0) & (r < r0 + 2)).astype(np.float32)
    return fftconvolve(cube, (k / k.sum())[None], mode="same", axes=(1, 2)).astype(np.float32)


def kernels(psi: np.ndarray) -> np.ndarray:
    """Per ring, the centre-to-ring cross-covariance at lags 0..MAX_LAG on the quiet patch, unit-normed."""
    m = slice(HALF, psi.shape[1] - HALF)
    a = psi[:, m, m]
    out = []
    for r0 in RINGS:
        b = ring(psi, r0=r0)[:, m, m]
        c = np.array([np.mean(a[: len(a) - lag] * b[lag:]) for lag in range(MAX_LAG + 1)])
        out.append(c / np.linalg.norm(c))
    return np.array(out, dtype=np.float32)


def egression(psi: np.ndarray, *, ker: np.ndarray) -> np.ndarray:
    """Egression amplitude H(x, t) = sum over rings and lags of kernel(lag) * ring(x, t + lag)."""
    t = len(psi)
    n = t + MAX_LAG + 1
    h = np.zeros_like(psi)
    for k, r0 in zip(ker, RINGS, strict=True):
        spec = np.fft.rfft(ring(psi, r0=r0), n=n, axis=0) * np.conj(np.fft.rfft(k, n=n))[:, None, None]
        h += np.fft.irfft(spec, n=n, axis=0)[:t]
    return h / len(RINGS)


def snapshot(h: np.ndarray, *, i_fl: int) -> tuple[np.ndarray, int]:
    """Egression power over each pixel's spatially smoothed mean in frames whose focus ends before onset."""
    p = np.abs(hilbert(h, axis=0)) ** 2
    pre = i_fl - MAX_LAG
    base = gaussian_filter(p[:pre].mean(axis=0), SMOOTH_MM / (STEP_DEG * MM_PER_DEG))
    return p / base, pre


def main() -> None:
    """Print each band's flare-site egression-power ratio against the pre-onset patch distribution, per onset."""
    t0 = time.time()
    frames, keys, lon_w, lat = sys.argv[1], _keys(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    onsets, out, kdir = (
        sys.argv[5].split(","),
        Path(sys.argv[6]),
        Path(sys.argv[7] if len(sys.argv) > 7 else sys.argv[6]),
    )
    out.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(glob.glob(f"{frames}/dop_*.fits")) if _trec(f) in keys]
    raw, times = patch(files, keys=keys, lon_w=lon_w, lat=lat, n=N)
    quiet = None
    yy, xx = np.indices((N, N)) - N / 2
    site = np.hypot(yy, xx) * STEP_DEG * MM_PER_DEG <= SITE_MM
    m = slice(HALF, N - HALF)
    for name, (lo, hi) in BANDS.items():
        cache = kdir / f"kernels_{name}.npy"
        if not cache.exists():
            quiet = quiet if quiet is not None else patch(files, keys=keys, lon_w=0.0, lat=0.0, n=QUIET_N)[0]
            np.save(cache, kernels(band(quiet, lo, hi)))
        h = egression(band(raw, lo, hi), ker=np.load(cache))
        for onset in onsets:
            i_fl = next(i for i, t in enumerate(times) if t >= onset)
            snap, pre = snapshot(h, i_fl=i_fl)
            ref = float(np.percentile(snap[:pre][:, m, m], 99.9))
            after = range(max(i_fl - 5, 0), min(i_fl + 30, len(times) - MAX_LAG))
            peaks = [float(snap[j][site].max()) for j in after]
            j = list(after)[int(np.argmax(peaks))]
            print(
                f"{name} mHz onset {onset}: pre 99.9th pct {ref:.2f}; "
                f"site max {max(peaks):.2f} at {times[j]} = {max(peaks) / ref:.2f}x",
                flush=True,
            )
    print(f"runtime s {time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
