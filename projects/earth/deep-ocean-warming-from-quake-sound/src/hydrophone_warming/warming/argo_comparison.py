"""Argo temperature along the Nias to H08 path beside the Nias-box seismic fit, under the rule frozen in probe.md.
Data: the Roemmich-Gilson 1-degree monthly Argo grid (2004-2018 base file and monthly extensions), cached in refdata.
Run in the probe folder through lab.py; imports template_matching.py's estimator so both sides use the same pair fit."""

import gzip
import shutil
from pathlib import Path

import httpx
import numpy as np
from netCDF4 import Dataset
from obspy.geodetics import gps2dist_azimuth
from obspy.geodetics.base import kilometers2degrees
from scipy import stats

from hydrophone_warming.warming.template_matching import NIAS, NIAS_BOX, S_PER_K, _hyd_coords, _ols, _pairs_fit

RG = "https://sio-argo.ucsd.edu/pub/www-argo/RG/"
CACHE = Path("dl/argo")
P_BAND = (500.0, 1500.0)  # dbar: the 2 Hz T-wave kernel sits near the SOFAR axis, about 1 km deep
NPTS, HAC_LAGS = 100, 12


def _file(name: str) -> Path:
    nc = CACHE / name.removesuffix(".gz")
    if not nc.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        gz = CACHE / name
        with httpx.stream("GET", RG + name, timeout=600, follow_redirects=True) as r:
            r.raise_for_status()
            with open(gz, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        with gzip.open(gz, "rb") as src, open(nc, "wb") as dst:
            shutil.copyfileobj(src, dst)
        gz.unlink()
    return nc


def _path_cells(lat: np.ndarray, *, lon: np.ndarray) -> list[tuple[int, int]]:
    h = _hyd_coords()["H08S1"]
    dist, az, _ = gps2dist_azimuth(*NIAS, *h)
    cells = []
    for s in np.linspace(0, dist / 1000, NPTS):
        # small-angle step along the initial azimuth is enough at 1-degree cells over 2,900 km
        la = NIAS[0] + kilometers2degrees(s) * np.cos(np.radians(az))
        lo = NIAS[1] + kilometers2degrees(s) * np.sin(np.radians(az)) / np.cos(np.radians(la))
        cells.append((int(np.abs(lat - la).argmin()), int(np.abs(lon - (lo % 360)).argmin())))
    return sorted(set(cells))


def _series() -> tuple[np.ndarray, np.ndarray]:
    base = Dataset(_file("RG_ArgoClim_Temperature_2019.nc.gz"))
    lat, lon, pres = base["LATITUDE"][:], base["LONGITUDE"][:] % 360, base["PRESSURE"][:]
    kp = np.flatnonzero((pres >= P_BAND[0]) & (pres <= P_BAND[1]))
    cells = _path_cells(np.asarray(lat), lon=np.asarray(lon))
    ii, jj = np.array(cells).T
    mean = base["ARGO_TEMPERATURE_MEAN"][kp][:, ii, jj]
    ok = ~np.ma.getmaskarray(mean).any(axis=0)
    print(f"{len(cells)} path cells, {int(ok.sum())} ocean; {len(kp)} levels {pres[kp[0]]:.0f}-{pres[kp[-1]]:.0f} dbar")
    tv = base["TIME"]
    if not str(tv.units).startswith("months since 2004-01-01"):
        raise ValueError(f"unexpected RG time units {tv.units!r}")
    mid = 2004 + np.floor(np.asarray(tv[:], dtype=float)) / 12 + 0.5 / 12  # mid-month, in years
    keep = np.flatnonzero((mid >= 2015) & (mid < 2019))
    an = base["ARGO_TEMPERATURE_ANOMALY"]
    rows = [(mid[k], an[k][kp][:, ii, jj][:, ok].mean()) for k in keep]
    for y in range(2019, 2026):
        for m in range(1, 13):
            ds = Dataset(_file(f"RG_ArgoClim_{y}{m:02d}_2019.nc.gz"))
            rows.append((y + (m - 0.5) / 12, ds["ARGO_TEMPERATURE_ANOMALY"][0][kp][:, ii, jj][:, ok].mean()))
    t, v = np.array(rows, dtype=float).T
    return t, v


def _hac_fit(t: np.ndarray, *, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = 2 * np.pi
    X = np.column_stack([np.ones_like(t), t - 2015, np.sin(w * t), np.cos(w * t)])
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    e = v - X @ beta
    xtx = np.linalg.inv(X.T @ X)
    s = (X * e[:, None]).T @ (X * e[:, None])
    for k in range(1, HAC_LAGS + 1):
        g = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None])
        s += (1 - k / (HAC_LAGS + 1)) * (g + g.T)
    return beta, np.sqrt(np.diag(xtx @ s @ xtx))


def _peak_month(a: float, *, b: float) -> float:
    # a sin(wt) + b cos(wt) peaks where wt = atan2(a, b); t in years from 1 January
    return (np.arctan2(a, b) / (2 * np.pi) % 1) * 12


def main() -> None:
    """Fit trend and yearly cycle to the Argo path series and print the frozen comparison with the seismic fit."""
    t, v = _series()
    beta, se = _hac_fit(t, v=v)
    tr, tr_se = beta[1] * 1000, se[1] * 1000
    amp, peak = np.hypot(beta[2], beta[3]) * 1000, _peak_month(beta[2], b=beta[3])
    print(f"Argo {t.min():.2f}-{t.max():.2f}, {len(t)} months: trend {tr:+.2f} +- {tr_se:.2f} mK/yr (HAC), "
          f"t {tr / tr_se:+.2f}; annual amplitude {amp:.1f} mK, warmest month {peak:.1f}")  # fmt: skip
    r = _ols(_pairs_fit(NIAS_BOX))
    G = r["G"]
    mk, mk_se = r["trend"] / S_PER_K * 1000, r["se"] / abs(S_PER_K) * 1000
    lo, hi = mk - stats.t.ppf(0.975, G - 1) * mk_se, mk + stats.t.ppf(0.975, G - 1) * mk_se
    # temperature is delay / S_PER_K, and S_PER_K < 0 flips the delay cycle's sign
    sa, sb = r["beta"][1] / S_PER_K, r["beta"][2] / S_PER_K
    s_amp, s_peak = np.hypot(sa, sb) * 1000, _peak_month(sa, b=sb)
    print(
        f"seismic Nias box: {mk:+.2f} mK/yr (95% {lo:+.2f} to {hi:+.2f}); annual {s_amp:.1f} mK, warmest {s_peak:.1f}"
    )
    trend_ok = lo <= tr <= hi
    gap = abs((peak - s_peak + 6) % 12 - 6)
    print(f"Argo trend inside seismic 95%: {trend_ok}; Argo warming at |t| >= 2: {tr / tr_se >= 2}")
    print(f"peak months {gap:.1f} apart, within 2: {gap <= 2}; amplitude ratio seismic/Argo {s_amp / amp:.2f}")
    print(f"independent support: {trend_ok and gap <= 2}")


if __name__ == "__main__":
    main()
