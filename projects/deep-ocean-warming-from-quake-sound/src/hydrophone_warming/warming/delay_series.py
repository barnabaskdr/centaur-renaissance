"""Fit a trend and an annual cycle to the Nias-H08 repeater delays, per probe.md's frozen reproduction test.
Arguments: PAIRS_TCONF_CSV   (catalogue_pair_cc.py tconf output; one row per pair, element and band)"""

import csv
import sys

import numpy as np
from scipy import stats

BAND = "1.5-2.5"  # Wu et al. 2020's band
T_CC = 0.6
S_PER_K = -5.46  # Wu et al. 2023's H08 sensitivity at 2 Hz, s per K of path-mean temperature
YEAR = 365.25

with open(sys.argv[1]) as fh:
    rows = [r for r in csv.DictReader(fh) if r["band"] == BAND and float(r["t_cc"]) >= T_CC]
t0 = np.datetime64("2015-01-01T00:00")


def years(s: str) -> float:
    """Return the years from 2015-01-01 to an ISO date."""
    return float((np.datetime64(s.rstrip("Z")) - t0) / np.timedelta64(1, "D")) / YEAR


t1 = np.array([years(r["t1"]) for r in rows])
t2 = np.array([years(r["t2"]) for r in rows])
d = np.array([float(r["t_delay_corr"]) for r in rows])
w = 2 * np.pi
full = np.column_stack([t2 - t1, np.sin(w * t2) - np.sin(w * t1), np.cos(w * t2) - np.cos(w * t1)])
n, k = full.shape
coef, res, *_ = np.linalg.lstsq(full, d, rcond=None)
rss = float(((d - full @ coef) ** 2).sum())
s2 = rss / (n - k)
se = np.sqrt(np.diag(s2 * np.linalg.inv(full.T @ full)))
trend_only = full[:, :1]
c1, *_ = np.linalg.lstsq(trend_only, d, rcond=None)
rss1 = float(((d - trend_only @ c1) ** 2).sum())
f = ((rss1 - rss) / 2) / (rss / (n - k))
p_season = float(stats.f.sf(f, 2, n - k))
amp = float(np.hypot(coef[1], coef[2]))
print(f"pairs {n} (band {BAND} Hz, T CC >= {T_CC}); span {t1.min() + 2015:.1f}-{t2.max() + 2015:.1f}")
print(f"trend {coef[0] * 1000:.1f} +- {se[0] * 1000:.1f} ms/yr, t = {coef[0] / se[0]:.2f}")
print(f"  as path-mean temperature {coef[0] / S_PER_K * 1000:.1f} +- {se[0] / abs(S_PER_K) * 1000:.1f} mK/yr")
print(f"annual cycle amplitude {amp * 1000:.1f} ms; F test against trend only p = {p_season:.4f}")
warming = coef[0] < 0 and coef[0] / se[0] <= -2
print(f"sign of warming recovered: {warming}; seasonal cycle: {p_season < 0.05}")
print("test", "passes" if warming or p_season < 0.05 else "fails")
