"""Reproduce the 2017-09-06 X9.3 sunquake from HMI 45 s Dopplergrams: transient location and a time-distance ripple."""

import glob
import json
import sys
import time

import numpy as np
from astropy.io import fits

t0 = time.time()
files = sorted(glob.glob(sys.argv[1] + "/dop_*.fits"))
# SUMS segments carry no WCS; use the DRMS keywords (CROTA2 near 180, so both axes flip)
with open(sys.argv[5]) as fh:
    meta = json.load(fh)
k = {x["name"]: x["values"] for x in meta["keywords"]}
lam, phi, B0 = np.radians(float(sys.argv[2])), np.radians(float(sys.argv[3])), np.radians(float(k["CRLT_OBS"][0]))
R, cd = float(k["RSUN_OBS"][0]), float(k["CDELT1"][0])
X = R * np.sin(lam) * np.cos(phi)
Y = R * (np.sin(phi) * np.cos(B0) - np.cos(phi) * np.cos(lam) * np.sin(B0))
x0 = round(float(k["CRPIX1"][0]) - 1 - X / cd)
y0 = round(float(k["CRPIX2"][0]) - 1 - Y / cd)
H = 160
cubes, times = [], []
for f in files:
    with fits.open(f) as h:
        d = h[1].data[y0 - H : y0 + H, x0 - H : x0 + H].astype(np.float64)
        cubes.append(d)
        b = f.split("dop_")[1]
        times.append(f"{b[0:4]}.{b[4:6]}.{b[6:8]}_{b[9:11]}:{b[11:13]}:{b[13:15]}")
cube = np.array(cubes)  # m/s
print("frames", len(files), "cutout", cube.shape, "centre px", x0, y0, "read s", round(time.time() - t0, 1))
diff = np.diff(cube, axis=0)
# impulsive transient: max |running difference| in central 60x60 px during 11:55-12:10 TAI
tt = times[1:]
idx = [i for i, t in enumerate(tt) if "11:55" <= t[11:16] <= "12:10"]
pre = [i for i, t in enumerate(tt) if t[11:16] < "11:53"]
core = np.abs(diff[:, H - 40 : H + 40, H - 40 : H + 40])
i, yy, xx = np.unravel_index(np.argmax(core[idx]), core[idx].shape)
ti = idx[i]
print(f"max |dV| {core[idx].max():.0f} m/s at {tt[ti]}, offset px ({xx - 40:d},{yy - 40:d})")
print(f"pre-flare 99.9th pct |dV| in core: {np.percentile(core[pre], 99.9):.0f} m/s")
cy, cx = H - 40 + yy, H - 40 + xx
# time-distance: azimuthal mean of running differences vs radius (0.5 arcsec px ~ 0.36 Mm at disk centre)
Y, X = np.indices(diff.shape[1:])
r = np.hypot(Y - cy, X - cx).astype(int)
nr = 120
td = np.array(
    [
        np.bincount(r.ravel(), weights=fr.ravel(), minlength=nr)[:nr]
        / np.maximum(np.bincount(r.ravel(), minlength=nr)[:nr], 1)
        for fr in diff
    ]
)
np.save(sys.argv[4] + "/td.npy", td)
# ripple statistic: rms of azimuthal mean in annulus 15-80 px, per frame, vs pre-flare frames
rms = td[:, 15:80].std(axis=1)
base = rms[pre]
for k in range(len(tt)):
    print(tt[k][11:19], f"{rms[k]:.1f}", f"{(rms[k] - base.mean()) / base.std():.1f}")
# ridge: for each frame after ti, radius of max |td| in 10-110 px
print(
    "ridge (min after transient, radius px):",
    [(round((k - ti) * 0.75, 2), int(10 + np.argmax(np.abs(td[k, 10:110])))) for k in range(ti, min(ti + 30, len(tt)))],
)
print("runtime s", round(time.time() - t0, 1))
