"""Odd-even test on each new culprit: fold its Kepler Bonus PSF flux at the KOI ephemeris, odd and even transits apart.
An odd-even depth difference above 3 sigma marks an eclipsing binary at twice the KOI period. Light curves fetched
here are deleted once measured.
Arguments: CLASSIFY_TXT UNNAMED_TXT PARENTS_TXT OUT_TSV"""

import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits

BASE = "https://archive.stsci.edu/hlsps/kbonus-bkg/lcs"
LINE = re.compile(r"fp\s+(K\d+\.\d+).*-> neighbour\s+nb (\S+) d=([\d.]+)\" depth=(-?\d+) snr=([\d.]+)")


def _fetch(fname: str) -> tuple[str | None, bool]:
    out = f"data/lcs/{fname}.fits"
    if os.path.exists(out):
        return out, False
    sid = fname.split("-")[-1]
    url = f"{BASE}/{sid[:4]}/{sid}/hlsp_kbonus-bkg_kepler_kepler_{fname}_kepler_v1.0_lc.fits"
    for _ in range(3):
        cmd = ["curl", "-sf", "--connect-timeout", "20", "--max-time", "180", "-o", out + ".part", url]
        if subprocess.run(cmd, check=False).returncode == 0:
            os.rename(out + ".part", out)
            return out, True
    return None, False


# neighbour_folds.py's fold window: in-transit within 0.35 durations, baseline 1 to 3 durations from mid-transit.
def _depth(t: np.ndarray, *, f: np.ndarray, period: float, t0: float, w: float, parity: int) -> tuple[float, float]:
    n = np.floor((t - t0 + 0.5 * period) / period).astype(int)
    keep = n % 2 == parity
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    inn, out = keep & (np.abs(ph) < 0.35 * w), keep & (np.abs(ph) > w) & (np.abs(ph) < 3 * w)
    if inn.sum() < 5 or out.sum() < 20:
        return np.nan, np.nan
    base = np.median(f[out])
    sig = 1e6 * 1.4826 * np.median(np.abs(f[out] / base - 1)) / np.sqrt(inn.sum())
    return 1e6 * (1 - np.median(f[inn]) / base), sig


def main() -> None:
    """Write one row per culprit with odd and even depths and their difference in sigma, then print the tally."""
    cls_path, unnamed_path, parents_path, out_path = sys.argv[1:5]
    with open(unnamed_path) as fh2:
        unnamed = set(fh2.read().split())
    with open(parents_path) as fh2:
        relayed = {line.split()[0] for line in fh2 if line.startswith("K")}
    with open("data/cumulative.csv", newline="") as fh:
        koi = {r["kepoi_name"]: r for r in csv.DictReader(fh)}
    with open(cls_path) as fh2:
        todo = [m for line in fh2 if (m := LINE.match(line)) and m[1] in unnamed and m[1] not in relayed]
    with ThreadPoolExecutor(8) as ex:
        names = sorted({m[2] for m in todo})  # a culprit shared by two KOIs is fetched once
        fetched = dict(zip(names, ex.map(_fetch, names), strict=True))
    tally = {"odd-even": 0, "consistent": 0, "unmeasured": 0}
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(("koi", "culprit", "dist", "depth", "odd", "even", "odd_even_sigma", "class"))
        for m in todo:
            fn, _ = fetched[m[2]]
            r = koi[m[1]]
            odd = even = (np.nan, np.nan)
            if fn:
                d = fits.open(fn)[1].data
                ok = np.isfinite(d["TIME"]) & np.isfinite(d["PSF_FLAT_FLUX"]) & (d["SAP_QUALITY"] == 0)
                t, f = d["TIME"][ok], d["PSF_FLAT_FLUX"][ok]
                args = {
                    "period": float(r["koi_period"]),
                    "t0": float(r["koi_time0bk"]),
                    "w": float(r["koi_duration"]) / 24,
                }
                odd, even = _depth(t, f=f, **args, parity=1), _depth(t, f=f, **args, parity=0)
            diff = abs(odd[0] - even[0]) / np.hypot(odd[1], even[1])
            cls = "unmeasured" if not np.isfinite(diff) else "odd-even" if diff > 3 else "consistent"
            tally[cls] += 1
            w.writerow((m[1], m[2], m[3], m[4], f"{odd[0]:.0f}", f"{even[0]:.0f}", f"{diff:.1f}", cls))
    for fn, new in fetched.values():
        if new and fn:
            os.remove(fn)
    print(f"culprits {len(todo)}; {tally}")


if __name__ == "__main__":
    main()
