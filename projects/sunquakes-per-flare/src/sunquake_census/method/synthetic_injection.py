"""Inject synthetic sunquakes into a flare-free egression patch and score them as time_distance_egression.py scores a
flare: an outgoing 6 mHz wavelet arriving at each distance on the measured travel times, decaying as distance^-1/2.
Usage: python -m sunquake_census.method.synthetic_injection FRAMES_DIR KEYS_JSON LON_W LAT TAUS_JSON ONSET_TAI...
(onsets as HH:MM:SS)"""

import glob
import json
import sys

import numpy as np

from sunquake_census.method.time_distance_egression import (
    CADENCE,
    MM_PER_DEG,
    RINGS,
    STEP_DEG,
    N,
    _keys,
    _trec,
    bandpass,
    patch,
    score,
)

AMPS = (0.05, 0.1, 0.15, 0.25, 0.5, 1.0)  # wavelet peak amplitude in units of the patch's band-passed rms
F0, SIGMA_S, R_MIN = 6e-3, 120.0, 6.0  # carrier Hz, envelope width s, inner radius Mm


def wave(n_t: int, *, i0: int, taus: list[int]) -> np.ndarray:
    """Unit-amplitude outgoing wavefield from the patch centre, emitted at frame i0."""
    yy, xx = np.indices((N, N)) - N / 2
    r = np.hypot(yy, xx) * STEP_DEG * MM_PER_DEG
    arrive = np.interp(r, RINGS + 1.0, np.array(taus) * CADENCE)
    t = (np.arange(n_t) - i0)[:, None, None] * CADENCE - arrive[None]
    g = np.exp(-0.5 * (t / SIGMA_S) ** 2) * np.cos(2 * np.pi * F0 * t)
    return (g * np.where(r >= R_MIN, np.sqrt(10.0 / np.maximum(r, R_MIN)), 0.0)[None]).astype(np.float32)


def main() -> None:
    """Print the score of each onset with no injection and at each amplitude."""
    frames, keys, lon_w, lat, taus = sys.argv[1], _keys(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), None
    with open(sys.argv[5]) as fh:
        taus = json.load(fh)
    files = [f for f in sorted(glob.glob(f"{frames}/dop_*.fits")) if _trec(f) in keys]
    raw, times = patch(files, keys=keys, lon_w=lon_w, lat=lat)
    psi = bandpass(raw)
    rms = float(psi.std())
    for hms in sys.argv[6:]:
        i0 = next(i for i, t in enumerate(times) if t[11:19] >= hms)
        w = wave(len(psi), i0=i0, taus=taus)
        row = [f"{score(psi, taus, i0)[0]:.2f}"] + [f"{score(psi + a * rms * w, taus, i0)[0]:.2f}" for a in AMPS]
        print(
            f"onset {times[i0]}: none {row[0]}; "
            + "; ".join(f"A={a} {v}" for a, v in zip(AMPS, row[1:], strict=False)),
            flush=True,
        )


if __name__ == "__main__":
    main()
