"""The DTSF preprint's frequency step on top of dtsf_agreement_rule.py: a window fires only when DTS3 fires and its
F-score (eq. 5: band power, cross-layer Morlet coherence with phase lag, kurtosis) reaches 0.70. Same events, seed and
control draws as dtsf_agreement_rule.py on the hourly stratum; rule and line are in probe.md, freeze of 2026-11-20.
Arguments: none   (from the probe folder)"""

import random
import sys

import numpy as np
from scipy.stats import kurtosis

from quake_precursors.claims.dtsf_agreement_rule import (
    BASE,
    CONTROLS,
    DECIDING,
    GAP_BAR,
    KILL_RATE,
    NEAR_DAYS,
    NEAR_KM,
    P_BAR,
    SEED,
    WINDOW,
    _anom,
    _eqs,
    _fires,
    _line,
    _olr,
    _quiet,
    _slhf,
)
from quake_precursors.claims.mexico_rule import _gc, _series
from quake_precursors.heldout.heldout_run import _strata

SPAN, PRIOR = 80, 30  # days of series fed to the wavelet; days before the window whose band power is the reference
W0, PERIODS, DJ = 6.0, (2.0, 10.0), 0.25  # Morlet centre frequency, the pre-seismic band in days, scale step in octaves
LAG, SIGMA_LAG = (0.5, 3.0), 1.0  # surface/atmosphere leads the ionosphere by 0.5-3 days; lag tolerance in days
WEIGHTS, F_BAR, F_SOFT = (0.25, 0.50, 0.25), 0.70, 0.50
FOURIER = 4 * np.pi / (W0 + np.sqrt(2 + W0**2))  # Morlet period per unit scale (Torrence and Compo 1998)


def _scales() -> np.ndarray:
    lo, hi = PERIODS[0] / FOURIER, PERIODS[1] / FOURIER
    return lo * 2 ** (DJ * np.arange(int(np.log2(hi / lo) / DJ) + 1))


def _cwt(x: np.ndarray, *, scales: np.ndarray) -> np.ndarray:
    n = len(x)
    m = 1 << int(np.ceil(np.log2(2 * n)))
    xf = np.fft.fft((x - x.mean()) / (x.std() or 1.0), m)
    w = 2 * np.pi * np.fft.fftfreq(m)
    out = np.empty((len(scales), n), complex)
    for k, s in enumerate(scales):
        psi = np.pi**-0.25 * np.sqrt(2 * np.pi * s) * (w > 0) * np.exp(-((s * w - W0) ** 2) / 2)
        out[k] = np.fft.ifft(xf * psi)[:n]
    return out


def _smooth(a: np.ndarray, *, scales: np.ndarray) -> np.ndarray:
    t = np.arange(a.shape[1])
    out = np.empty_like(a)
    for k, s in enumerate(scales):
        g = np.exp(-((t[:, None] - t[None, :]) ** 2) / (2 * s**2))
        out[k] = (g / g.sum(axis=1, keepdims=True)) @ a[k]
    box = max(1, round(0.6 / DJ))
    kern = np.ones(box) / box
    return np.apply_along_axis(lambda c: np.convolve(c, kern, mode="same"), 0, out)


def _f_score(tec: np.ndarray, slhf: np.ndarray, olr: np.ndarray) -> float:
    scales = _scales()
    periods = scales * FOURIER
    win = slice(SPAN - WINDOW, SPAN)
    pre = slice(SPAN - WINDOW - PRIOR, SPAN - WINDOW)
    w = {k: _cwt(v, scales=scales) for k, v in (("tec", tec), ("slhf", slhf), ("olr", olr))}
    gains = []
    for v in w.values():
        p = np.abs(v) ** 2 / scales[:, None]
        gains.append(10 * np.log10(p[:, win].mean() / p[:, pre].mean()))
    f1 = min(1.0, max(0.0, float(np.mean(gains)) / 6))
    sx = _smooth(np.abs(w["tec"]) ** 2 / scales[:, None], scales=scales)
    f2s = []
    for k in ("slhf", "olr"):
        cross = w[k] * np.conj(w["tec"])
        sxy = _smooth(cross / scales[:, None], scales=scales)
        sy = _smooth(np.abs(w[k]) ** 2 / scales[:, None], scales=scales)
        coh = (np.abs(sxy) ** 2 / (sx * sy))[:, win]
        dt_lag = np.angle(sxy[:, win]) * periods[:, None] / (2 * np.pi)  # > 0: the lower layer leads
        lag = float((coh * dt_lag).sum() / coh.sum())  # coherence-weighted, as the preprint weights lag by coherence
        miss = max(LAG[0] - lag, 0.0, lag - LAG[1])
        f2s.append(float(coh.mean()) * np.exp(-miss / SIGMA_LAG))
    f2 = float(np.mean(f2s))
    f3 = max(0.0, (float(kurtosis(tec[win] - np.median(tec[pre]))) - 0.25) / 2.5)
    return WEIGHTS[0] * f1 + WEIGHTS[1] * f2 + WEIGHTS[2] * f3


def _window(params: list[np.ndarray], *, flags: np.ndarray, quiet: np.ndarray, i: int) -> tuple[bool, float] | None:
    if i - SPAN < 0 or any(np.isnan(p[i - SPAN : i]).any() for p in params):
        return None
    dts = _fires(params=params, flags=flags, quiet=quiet, i_ref=i)
    return bool(dts), _f_score(*(p[i - SPAN : i] for p in params))


def main() -> None:
    """Score the hourly stratum with DTS3 alone and with the F-score at 0.70 and 0.50, and print the frozen line."""
    s = next(x for x in _strata() if x.name == DECIDING)
    arr = np.load(s.stack, mmap_mode="r")
    n = arr.shape[0]
    eqs = _eqs()
    use = [e for e in eqs if s.first <= e[0] <= s.last_map and abs(e[1]) <= 85]
    sites = [(lat, lon) for _, lat, lon in use]
    slhf, olr, quiet = (
        _slhf(first=s.first, n=n, sites=sites),
        _olr(first=s.first, n=n, sites=sites),
        _quiet(s.first, n=n),
    )
    rng = random.Random(SEED)
    ev: list[tuple[bool, float]] = []
    ct: list[tuple[bool, float]] = []
    for j, (day, lat, lon) in enumerate(use):
        with np.errstate(all="ignore"):
            tec = np.nanmean(_series(arr=arr, lat=lat, lon=lon), axis=1)
        params = [tec, slhf[:, j], olr[:, j]]
        flags = _anom(np.nan_to_num(tec)) & _anom(np.nan_to_num(slhf[:, j])) & _anom(np.nan_to_num(olr[:, j]))
        i_ref = (day - s.first).days
        if _fires(params=params, flags=flags, quiet=quiet, i_ref=i_ref) is None:
            continue
        near = [(e[0] - s.first).days for e in eqs if _gc(lat, b=lon, c=e[1], d=e[2]) <= NEAR_KM]
        cands = [i for i in range(WINDOW + BASE, n) if all(abs(i - m) > NEAR_DAYS for m in near)]
        picks = rng.sample(cands, min(CONTROLS, len(cands)))
        if (e := _window(params=params, flags=flags, quiet=quiet, i=i_ref)) is not None:
            ev.append(e)
        ct.extend(g for i in picks if (g := _window(params=params, flags=flags, quiet=quiet, i=i)) is not None)
    for name, bar in (("DTS3", None), ("DTSF 0.70", F_BAR), ("DTSF 0.50", F_SOFT)):
        h, k, p, pv = _line(*([d and (bar is None or f >= bar) for d, f in x] for x in (ev, ct)))
        verdict = ("PASS" if pv < P_BAR and h / k - p >= GAP_BAR else "FAIL") if bar == F_BAR else "exploratory"
        print(f"{name}: {h}/{k} vs {p:.3f} of {len(ct)} P {pv:.4f} gap {h / k - p:+.3f} {verdict}")
        print(f"  control firing below {KILL_RATE}: {p < KILL_RATE}")
    fe, fc = np.array([f for _, f in ev]), np.array([f for _, f in ct])
    print(f"F median: events {np.median(fe):.3f}, controls {np.median(fc):.3f}")
    print(f"share with F >= {F_BAR}: events {np.mean(fe >= F_BAR):.3f}, controls {np.mean(fc >= F_BAR):.3f}")


if __name__ == "__main__":
    main() if len(sys.argv) == 1 else sys.exit("usage: dtsf_frequency_step.py")
