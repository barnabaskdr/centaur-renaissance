"""Full-size confirmed-planet control for the culprit rule: neighbour_folds' fetch and fold on a fresh seeded draw.
Rule frozen in probe.md on 2026-10-29.
Arguments: N OUT_JSON"""

import csv
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits
from astropy.table import Table

nns = Table.read("data/kois-nns.fits")
with open("data/cumulative.csv") as fh:
    rows = list(csv.DictReader(fh))
co = [
    r
    for r in rows
    if r["koi_disposition"] == "FALSE POSITIVE" and r["koi_fpflag_co"] == "1" and r["koi_fpflag_nt"] == "0"
]
conf = [r for r in rows if r["koi_disposition"] == "CONFIRMED"]
with open("out/sample.json") as fh:
    used = {r["koi"] for r in json.load(fh) if r["set"] == "confirmed"}
rng = random.Random(20261029)
pick = []
ctrl = rng.sample([r for r in conf if r["kepoi_name"] not in used], int(sys.argv[1]))
BASE = "https://archive.stsci.edu/hlsps/kbonus-bkg/lcs"


def path(fname):
    """Return a KBONUS-BKG light curve's archive path below BASE."""
    sid = fname.split("-")[-1]
    return f"{sid[:4]}/{sid}/hlsp_kbonus-bkg_kepler_kepler_{fname}_kepler_v1.0_lc.fits"


def fetch(fname):
    """Download a KBONUS-BKG light curve into data/lcs/, returning its path or None."""
    out = f"data/lcs/{fname}.fits"
    if not os.path.exists(out):
        for _ in range(3):
            r = subprocess.run(
                [
                    "curl",
                    "-sf",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "180",
                    "-o",
                    out + ".part",
                    f"{BASE}/{path(fname)}",
                ]
            )
            if r.returncode == 0:
                os.rename(out + ".part", out)
                break
    return out if os.path.exists(out) else None


def fold(fn, *, P, t0, dur_h):
    """Fold a light curve at the planet's ephemeris and return its depths and significance, or None."""
    d = fits.open(fn)[1].data
    t, f, q, _m = d["TIME"], d["PSF_FLAT_FLUX"], d["SAP_QUALITY"], d["FLATTEN_MASK"]
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[ok], f[ok]
    if len(t) < 500:
        return None
    raw = d["FLUX"][ok]
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    w = dur_h / 24.0
    inn = np.abs(ph) < 0.35 * w
    out = (np.abs(ph) > 1.0 * w) & (np.abs(ph) < 3 * w)
    if inn.sum() < 5 or out.sum() < 20:
        return None
    base = np.median(f[out])
    depth = 1e6 * (1 - np.median(f[inn]) / base)
    sig = 1e6 * 1.4826 * np.median(np.abs(f[out] / base - 1)) / np.sqrt(inn.sum())
    # secondary-eclipse depth at phase 0.5 (circular assumption)
    ph2 = ((t - t0) % P) - 0.5 * P
    in2 = np.abs(ph2) < 0.35 * w
    out2 = (np.abs(ph2) > w) & (np.abs(ph2) < 3 * w)
    d2 = 1e6 * (1 - np.median(f[in2]) / np.median(f[out2])) if in2.sum() > 5 and out2.sum() > 20 else np.nan
    return dict(depth=depth, snr=depth / sig, n_in=int(inn.sum()), flux=float(np.nanmedian(raw)), sec=d2)


res = []
for label, group in (("fp", pick), ("confirmed", ctrl)):
    for r in group:
        k = int(r["kepid"])
        sel = nns["nn_koi"] == k
        srcs = list(zip(nns["fname"][sel], nns["nn_dist"][sel], nns["gaia_designation"][sel], strict=False))
        with ThreadPoolExecutor(8) as ex:
            files = list(ex.map(fetch, [s[0] for s in srcs]))
        out = []
        for (fname, dist, gid), fn in zip(srcs, files, strict=False):
            if fn is None:
                out.append(dict(fname=str(fname), dist=float(dist), missing=True))
                continue
            try:
                m = fold(fn, P=float(r["koi_period"]), t0=float(r["koi_time0bk"]), dur_h=float(r["koi_duration"]))
            except Exception as e:
                m = dict(err=str(e))
            out.append(dict(fname=str(fname), gaia=str(gid), dist=float(dist), **(m or dict(short=True))))
        res.append(
            dict(
                set=label,
                koi=r["kepoi_name"],
                kepid=k,
                P=float(r["koi_period"]),
                koi_depth=float(r["koi_depth"] or 0),
                srcs=out,
            )
        )
        print(label, r["kepoi_name"], len(srcs), flush=True)
with open(sys.argv[2], "w") as fh:
    json.dump(res, fh, indent=1, default=float)
