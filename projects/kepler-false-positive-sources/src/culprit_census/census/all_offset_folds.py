"""Fold every centroid-offset false positive's host and <30 arcsec neighbours with neighbour_folds' fetch and fold.
Resumable and disk-bounded: KOIs already in OUT_JSONL are skipped, light curves fetched here are deleted once folded,
and a run stops after BUDGET_S so each stays under half an hour.
Arguments: OUT_JSONL"""

import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits
from astropy.table import Table

BASE = "https://archive.stsci.edu/hlsps/kbonus-bkg/lcs"
BUDGET_S = 25 * 60
HOSTS_PER_BATCH = 20


def _path(fname: str) -> str:
    sid = fname.split("-")[-1]
    return f"{sid[:4]}/{sid}/hlsp_kbonus-bkg_kepler_kepler_{fname}_kepler_v1.0_lc.fits"


def _fetch(fname: str) -> tuple[str | None, bool]:
    out = f"data/lcs/{fname}.fits"
    if os.path.exists(out):
        return out, False
    for _ in range(3):
        cmd = [
            "curl",
            "-sf",
            "--connect-timeout",
            "20",
            "--max-time",
            "180",
            "-o",
            out + ".part",
            f"{BASE}/{_path(fname)}",
        ]
        if subprocess.run(cmd, check=False).returncode == 0:
            os.rename(out + ".part", out)
            return out, True
    return None, False


def _fold(fn: str, *, period: float, t0: float, dur_h: float) -> dict | None:
    d = fits.open(fn)[1].data
    t, f, q = d["TIME"], d["PSF_FLAT_FLUX"], d["SAP_QUALITY"]
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[ok], f[ok]
    if len(t) < 500:
        return None
    raw = d["FLUX"][ok]
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    w = dur_h / 24.0
    inn = np.abs(ph) < 0.35 * w
    out = (np.abs(ph) > 1.0 * w) & (np.abs(ph) < 3 * w)
    if inn.sum() < 5 or out.sum() < 20:
        return None
    base = np.median(f[out])
    depth = 1e6 * (1 - np.median(f[inn]) / base)
    sig = 1e6 * 1.4826 * np.median(np.abs(f[out] / base - 1)) / np.sqrt(inn.sum())
    ph2 = ((t - t0) % period) - 0.5 * period
    in2 = np.abs(ph2) < 0.35 * w
    out2 = (np.abs(ph2) > w) & (np.abs(ph2) < 3 * w)
    d2 = 1e6 * (1 - np.median(f[in2]) / np.median(f[out2])) if in2.sum() > 5 and out2.sum() > 20 else np.nan
    return {"depth": depth, "snr": depth / sig, "n_in": int(inn.sum()), "flux": float(np.nanmedian(raw)), "sec": d2}


def _record(row: dict, *, srcs: list, files: dict) -> dict:
    out = []
    for fname, dist, gid in srcs:
        fn = files[fname]
        if fn is None:
            out.append({"fname": fname, "dist": dist, "missing": True})
            continue
        try:
            m = _fold(
                fn, period=float(row["koi_period"]), t0=float(row["koi_time0bk"]), dur_h=float(row["koi_duration"])
            )
        except (OSError, KeyError, ValueError) as err:
            m = {"err": str(err)}
        out.append({"fname": fname, "gaia": gid, "dist": dist, **(m or {"short": True})})
    koi_depth = float(row["koi_depth"] or 0)
    return {"set": "fp", "koi": row["kepoi_name"], "kepid": int(row["kepid"]), "P": float(row["koi_period"]),
            "koi_depth": koi_depth, "srcs": out}  # fmt: skip


def main() -> None:
    """Fold the next batches of KOIs within the time budget and append one JSON line per KOI."""
    out_path = sys.argv[1]
    nns = Table.read("data/kois-nns.fits")
    by_host: dict[int, list] = {}
    for fname, k, dist, gid in zip(nns["fname"], nns["nn_koi"], nns["nn_dist"], nns["gaia_designation"], strict=True):
        by_host.setdefault(int(k), []).append((str(fname), float(dist), str(gid)))
    with open("data/cumulative.csv", newline="") as fh:
        rows = [
            r
            for r in csv.DictReader(fh)
            if r["koi_disposition"] == "FALSE POSITIVE" and r["koi_fpflag_co"] == "1" and r["koi_fpflag_nt"] == "0"
        ]
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as fh:
            done = {json.loads(line)["koi"] for line in fh}
    todo = [r for r in rows if r["kepoi_name"] not in done]
    hosts = sorted({int(r["kepid"]) for r in todo})
    start, written = time.monotonic(), 0
    with open(out_path, "a") as fh, ThreadPoolExecutor(8) as ex:
        for i in range(0, len(hosts), HOSTS_PER_BATCH):
            if time.monotonic() - start > BUDGET_S:
                break
            batch = set(hosts[i : i + HOSTS_PER_BATCH])
            names = sorted({s[0] for k in batch for s in by_host.get(k, [])})
            fetched = dict(zip(names, ex.map(_fetch, names), strict=True))
            files = {n: fn for n, (fn, _) in fetched.items()}
            for r in todo:
                if int(r["kepid"]) in batch:
                    fh.write(
                        json.dumps(_record(r, srcs=by_host.get(int(r["kepid"]), []), files=files), default=float) + "\n"
                    )
                    written += 1
            fh.flush()
            for fn, new in fetched.values():
                if new and fn:
                    os.remove(fn)
            print(f"hosts {min(i + HOSTS_PER_BATCH, len(hosts))} of {len(hosts)}; KOIs written {written}", flush=True)
    print(f"done {len(done) + written} of {len(rows)} KOIs")


if __name__ == "__main__":
    main()
