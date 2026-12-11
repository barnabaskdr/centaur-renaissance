"""Extract per-epoch unTimely W1/W2 photometry (Vega = 22.5 - 2.5 log10 flux) within R arcsec of a target."""

import glob
import sys
from datetime import datetime, timedelta

import numpy as np
from astropy.io import fits

d, ra0, de0, R = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
res = {}
for f in sorted(glob.glob(f"{d}/*.cat.fits.gz")):
    t = fits.getdata(f, 1)
    if f == sorted(glob.glob(f"{d}/*.cat.fits.gz"))[0]:
        print("columns:", t.columns.names)
    sep = np.hypot((t["ra"] - ra0) * np.cos(np.radians(de0)), t["dec"] - de0) * 3600
    m = sep < R
    band = "w1" if "_w1_" in f else "w2"
    for r, s in zip(t[m], sep[m], strict=False):
        if r["flux"] <= 0:
            continue
        k = (round(float(r["MJDMEAN"]), 0),)
        res.setdefault(round(float(r["MJDMEAN"])), {})[band] = (22.5 - 2.5 * np.log10(r["flux"]), s)

print("date        W1      W2     W1-W2  sep")
for k in sorted(res):
    v = res[k]
    w1 = v.get("w1", (np.nan, 0))
    w2 = v.get("w2", (np.nan, 0))
    print(
        (datetime(1858, 11, 17) + timedelta(days=k)).date(),
        f"{w1[0]:6.3f} {w2[0]:6.3f} {w1[0] - w2[0]:6.3f} {w1[1]:.1f}",
    )
