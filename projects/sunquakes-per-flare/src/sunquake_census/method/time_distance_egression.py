"""Time-distance egression for one flare from HMI 45 s full-disk Dopplergrams: track a heliographic patch, band-pass
5-7 mHz, measure travel time against distance on a quiet disk-centre patch (cached in OUT_DIR), then stack annulus
signals at those delays. Method development on the 2017-09-06 X9.3 flare, not a frozen detector.
Usage: time_distance_egression.py FRAMES_DIR KEYS_JSON LON_W LAT FLARE_TAI OUT_DIR"""

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve, hilbert

N, STEP_DEG = 320, 0.03  # patch side in pixels and heliographic degrees per pixel
MM_PER_DEG = np.pi / 180 * 696.0
CADENCE = 45.0
BAND = (5e-3, 7e-3)
RINGS = np.arange(8.0, 40.0, 2.0)  # annulus inner radii, Mm; each 2 Mm wide
PUPIL = (15.0, 35.0)  # Mm, the rings stacked for egression
MAX_LAG = 50  # frames
HALF = 115  # ring kernel half-width, px: 41.9 Mm, past the outer ring
QUIET_N = 700  # quiet patch at disk centre for travel times, 25 Mm per side past the flare patch's reach
SITE_MM = 10.0


def _keys(path: str) -> dict[str, dict[str, float]]:
    with open(path) as fh:
        d = json.load(fh)
    names = [k["name"] for k in d["keywords"]]
    rows = zip(*[k["values"] for k in d["keywords"]], strict=False)
    return {r[0]: {n: float(v) for n, v in zip(names[1:], r[1:], strict=False)} for r in rows}


def patch(files: list[str], *, keys: dict, lon_w: float, lat: float, n: int = N) -> tuple[np.ndarray, list[str]]:
    """Doppler cube on a fixed Carrington grid of n pixels a side, tracked at the Carrington rate."""
    k0 = keys[_trec(files[0])]
    lon_c = k0["CRLN_OBS"] + lon_w
    g = (np.arange(n) - n / 2) * STEP_DEG
    LON, LAT = np.meshgrid(lon_c + g, lat + g)
    cube, times = [], []
    for f in files:
        t = _trec(f)
        k = keys[t]
        lam, phi, b0 = np.radians(LON - k["CRLN_OBS"]), np.radians(LAT), np.radians(k["CRLT_OBS"])
        x = k["RSUN_OBS"] * np.cos(phi) * np.sin(lam)
        y = k["RSUN_OBS"] * (np.sin(phi) * np.cos(b0) - np.cos(phi) * np.cos(lam) * np.sin(b0))
        px, py = k["CRPIX1"] - 1 - x / k["CDELT1"], k["CRPIX2"] - 1 - y / k["CDELT1"]
        with fits.open(f) as h:
            img = np.nan_to_num(h[1].data.astype(np.float64))
        cube.append(map_coordinates(img, [py, px], order=1))
        times.append(t)
    return np.array(cube, dtype=np.float32), times


def _trec(f: str) -> str:
    b = Path(f).name[4:19]
    return f"{b[0:4]}.{b[4:6]}.{b[6:8]}_{b[9:11]}:{b[11:13]}:{b[13:15]}_TAI"


def bandpass(cube: np.ndarray) -> np.ndarray:
    """Remove a plane per frame and band-pass the cube to 5-7 mHz."""
    yy, xx = np.indices(cube.shape[1:])
    A = np.stack([np.ones(yy.size), yy.ravel(), xx.ravel()], axis=1)
    coef = np.linalg.lstsq(A, cube.reshape(len(cube), -1).T, rcond=None)[0]
    c = cube - (A @ coef).T.reshape(cube.shape)  # a plane per frame: frame-wide offsets are not waves
    c -= c.mean(axis=0)
    spec = np.fft.rfft(c, axis=0)
    f = np.fft.rfftfreq(len(c), CADENCE)
    w = np.exp(-0.5 * ((f - np.mean(BAND)) / ((BAND[1] - BAND[0]) / 2)) ** 2)
    return np.fft.irfft(spec * w[:, None, None], n=len(c), axis=0).astype(np.float32)


def _kernel(r0: float) -> np.ndarray:
    yy, xx = np.indices((2 * HALF + 1, 2 * HALF + 1)) - HALF
    r = np.hypot(yy, xx) * STEP_DEG * MM_PER_DEG
    k = ((r >= r0) & (r < r0 + 2)).astype(np.float32)
    return k / k.sum()


def ring(cube: np.ndarray, *, r0: float) -> np.ndarray:
    """Annulus mean of width 2 Mm and inner radius r0 around every pixel, per frame."""
    return fftconvolve(cube, _kernel(r0)[None], mode="same", axes=(1, 2)).astype(np.float32)


def travel_times(psi: np.ndarray) -> list[int]:
    """Per ring, the lag in frames of the centre-to-ring cross-covariance envelope peak, both lag signs averaged."""
    m = slice(HALF, psi.shape[1] - HALF)
    a = psi[:, m, m]
    taus = []
    for r0 in RINGS:
        b = ring(psi, r0=r0)[:, m, m]
        c = np.array([np.mean(a[: len(a) - L] * b[L:]) + np.mean(b[: len(b) - L] * a[L:]) for L in range(MAX_LAG)])
        env = np.abs(hilbert(c))
        taus.append(int(np.argmax(env[2:]) + 2))
        print(
            f"ring {r0:.0f} Mm: peak lag {taus[-1]} frames; env " + " ".join(f"{v / env.max():.2f}" for v in env[::2]),
            flush=True,
        )
    return taus


def score(psi: np.ndarray, taus: list[int], i_fl: int) -> tuple[float, float, float, int, np.ndarray]:
    """Flare-site egression peak over the 30 frames from onset, over the patch's pre-onset 99.9th percentile."""
    T, m = len(psi), slice(HALF, N - HALF)
    use = [i for i, r0 in enumerate(RINGS) if PUPIL[0] <= r0 < PUPIL[1]]
    eg = np.zeros_like(psi)
    for i in use:
        eg[: T - taus[i]] += ring(psi, r0=RINGS[i])[taus[i] :]
    power = np.abs(hilbert(eg / len(use), axis=0)) ** 2
    yy, xx = np.indices((N, N)) - N / 2
    site = np.hypot(yy, xx) * STEP_DEG * MM_PER_DEG <= SITE_MM
    lmax = max(taus[i] for i in use)
    ref = float(np.percentile(power[: i_fl - lmax][:, m, m], 99.9))
    after = list(range(i_fl, min(i_fl + 30, T - lmax)))
    peaks = [float(power[j][site].max()) for j in after]
    j = after[int(np.argmax(peaks))]
    off = (np.array(np.unravel_index(np.argmax(power[j]), power[j].shape)) - N / 2) * STEP_DEG * MM_PER_DEG
    return max(peaks) / ref, max(peaks), ref, j, off


def main() -> None:
    """Print the travel-time curve and the egression detection at the flare site."""
    t0 = time.time()
    frames, keys, lon_w, lat, flare = (
        sys.argv[1],
        _keys(sys.argv[2]),
        float(sys.argv[3]),
        float(sys.argv[4]),
        sys.argv[5],
    )
    out = Path(sys.argv[6])
    out.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(glob.glob(f"{frames}/dop_*.fits")) if _trec(f) in keys]
    raw, times = patch(files, keys=keys, lon_w=lon_w, lat=lat)
    print(f"frames {len(times)} {times[0]}..{times[-1]}; patch read s {time.time() - t0:.0f}", flush=True)
    cache = out / "taus.json"
    if cache.exists():
        taus = json.loads(cache.read_text())
    else:
        quiet, _ = patch(files, keys=keys, lon_w=0.0, lat=0.0, n=QUIET_N)
        taus = travel_times(bandpass(quiet))
        cache.write_text(json.dumps(taus))
    print(f"quiet patch done s {time.time() - t0:.0f}", flush=True)
    psi = bandpass(raw)
    i_fl = next(i for i, t in enumerate(times) if t >= flare)
    ratio, peak, ref, j, off = score(psi, taus, i_fl)
    print(f"pre-flare egression power 99.9th pct {ref:.3g}; flare-site max {peak:.3g} at {times[j]} = {ratio:.1f}x")
    print(f"patch max at that frame, offset from site (y, x) Mm {off[0]:+.1f} {off[1]:+.1f}")
    print(f"runtime s {time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
