"""Count catalogue candidate repeater pairs in a ComCat CSV (South Sandwich box, 2005-2025)."""

import sys

import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
df = df[df["type"] == "earthquake"]
print("events M>=4 (all depths):", len(df))
sh = df[df["depth"] <= 50].reset_index(drop=True)
print("events M>=4 depth<=50 km:", len(sh))
print("by magType:", sh["magType"].value_counts().to_dict())
t = pd.to_datetime(sh["time"])
print("2021-08 M8.1 sequence share (2021-08-12..2021-12-31):", int(((t >= "2021-08-12") & (t < "2022-01-01")).sum()))
lat = np.radians(sh["latitude"].values)
lon = np.radians(sh["longitude"].values)
m = sh["mag"].values
R = 6371.0
dlat = lat[:, None] - lat[None, :]
dlon = lon[:, None] - lon[None, :]
a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
d = 2 * R * np.arcsin(np.sqrt(a))
dm = np.abs(m[:, None] - m[None, :])
dt_days = np.abs((t.values[:, None] - t.values[None, :]) / np.timedelta64(1, "D"))
iu = np.triu_indices(len(sh), 1)
D, DM, DT = d[iu], dm[iu], dt_days[iu]
for lab, sel in [
    ("pairs <=60 km (Wu 2020 prefilter)", D <= 60),
    ("pairs <=5 km", D <= 5),
    ("pairs <=5 km, |dM|<=0.2", (D <= 5) & (DM <= 0.2)),
    ("pairs <=5 km, |dM|<=0.2, dt>=30 d", (D <= 5) & (DM <= 0.2) & (DT >= 30)),
    ("pairs <=5 km, |dM|<=0.2, dt>=365 d", (D <= 5) & (DM <= 0.2) & (DT >= 365)),
    ("pairs <=10 km, |dM|<=0.2, dt>=365 d", (D <= 10) & (DM <= 0.2) & (DT >= 365)),
]:
    print(f"{lab}: {int(sel.sum())}")
sel = (D <= 5) & (DM <= 0.2) & (DT >= 30)
ev = np.unique(np.concatenate([iu[0][sel], iu[1][sel]]))
print("distinct events in <=5km/dM0.2/dt30 pairs:", len(ev))
yrs = t.iloc[ev].dt.year.value_counts().sort_index()
print("years covered by those events:", yrs.to_dict())
print(
    "median horizontalError km (where given):",
    sh["horizontalError"].median(),
    "n=",
    sh["horizontalError"].notna().sum(),
)
