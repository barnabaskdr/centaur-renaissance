"""Candidate pairs among the larger shallow events usable at H10 (open data from 2015)."""

import sys

import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
df = df[(df["type"] == "earthquake") & (df["depth"] <= 50)]
t = pd.to_datetime(df["time"])
df = df[t >= "2015-01-01"].reset_index(drop=True)
t = pd.to_datetime(df["time"])
for mmin in [5.0, 5.3, 5.5]:
    s = df[df["mag"] >= mmin].reset_index(drop=True)
    ts = pd.to_datetime(s["time"])
    la, lo, m = np.radians(s["latitude"].values), np.radians(s["longitude"].values), s["mag"].values
    a = (
        np.sin((la[:, None] - la[None]) / 2) ** 2
        + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[:, None] - lo[None]) / 2) ** 2
    )
    d = 2 * 6371 * np.arcsin(np.sqrt(a))
    dm = np.abs(m[:, None] - m[None])
    dt = np.abs((ts.values[:, None] - ts.values[None]) / np.timedelta64(1, "D"))
    iu = np.triu_indices(len(s), 1)
    sel = (d[iu] <= 10) & (dm[iu] <= 0.3) & (dt[iu] >= 30)
    ex21 = ~(((ts >= "2021-08-12") & (ts < "2022-01-01")).values)
    print(
        f"M>={mmin}, 2015-2025, depth<=50: {len(s)} events ({int(ex21.sum())} outside 2021-08-12..12-31); "
        f"pairs <=10 km, |dM|<=0.3, dt>=30 d: {int(sel.sum())}"
    )
