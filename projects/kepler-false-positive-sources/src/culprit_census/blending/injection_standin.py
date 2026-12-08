"""Pixel-injection test of the census culprit rule (probe.md, "Culprit injection test"). fetch: four long-cadence TPFs
per drawn star; run: fit each listed source's Kepler PRF to every cadence, inject box eclipses into a neighbour or the
host, fold and apply culprit_rule's rule (calibrators at the KOI's ephemeris); TPFs in data/tpf/, out in out/inject/.
Arguments: fetch|run|read PRF_DIR; run from the probe folder"""

import csv
import functools
import json
import math
import operator
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from culprit_census.blending.dilution_prf import SUB, _prf_at

SEED, N_HOSTS, N_CAL, N_Q = 20261111, 60, 20, 4
SNR = 7.0  # culprit_rule.py's
TPF = "https://archive.stsci.edu/missions/kepler/target_pixel_files/{}/{}/"
NAME = re.compile(r"kplr\d{9}-\d{13}_lpd-targ\.fits\.gz")
TPFS, OUT = Path("data/tpf"), Path("out/inject")
DEV_ONLY = 11446443  # KOI-1, used to build this script, so never drawn
BUDGET_S = 25 * 60


def _draw() -> tuple[list[dict], list[dict]]:
    with open("data/cumulative.csv") as fh:
        cum = {r["kepoi_name"]: r for r in csv.DictReader(fh)}
    nns = Table.read("data/kois-nns.fits")
    hosts = {int(k) for k, d in zip(nns["nn_koi"], nns["nn_dist"], strict=False) if d > 0}
    with open("out/controls300_classify.txt") as fh:
        ok = [ln.split()[1] for ln in fh if "-> host" in ln]
    ok = sorted(k for k in ok if int(cum[k]["kepid"]) in hosts and int(cum[k]["kepid"]) != DEV_ONLY)
    ctrl = [cum[k] | {"role": "inject"} for k in random.Random(SEED).sample(ok, N_HOSTS)]
    same = {}
    with open("out/census_all_xmatch.txt") as fh:
        for line in fh:
            p = [x.strip() for x in line.split("|")]
            if len(p) > 7 and p[0].startswith("K") and p[7].startswith("same") and p[1].startswith(("kic-", "gaia-")):
                same[p[0]] = p[1]
    cal = sorted(same)
    cal = [cum[k] | {"role": "calibrate", "culprit": same[k]} for k in random.Random(SEED + 1).sample(cal, N_CAL)]
    return ctrl, cal


def _get(url: str) -> bytes:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=180) as fh:
                return fh.read()
        except OSError:
            time.sleep(2**attempt)
    raise OSError(f"failed: {url}")


def fetch() -> None:
    """Download N_Q seeded long-cadence TPFs per drawn star, until BUDGET_S; rerun to resume."""
    start = time.time()
    for r in functools.reduce(operator.iadd, _draw(), []):
        kic = f"{int(r['kepid']):09d}"
        d = TPFS / kic
        if d.exists() and len(list(d.glob("*.fits.gz"))) >= N_Q:
            continue
        if time.time() - start > BUDGET_S:
            print("budget spent; rerun", flush=True)
            return
        names = sorted(set(NAME.findall(_get(TPF.format(kic[:4], kic)).decode())))
        d.mkdir(parents=True, exist_ok=True)
        for n in random.Random(SEED + int(kic)).sample(names, min(N_Q, len(names))):
            if not (d / n).exists():
                (d / f"{n}.part").write_bytes(_get(TPF.format(kic[:4], kic) + n))
                (d / f"{n}.part").replace(d / n)
        print(r["kepoi_name"], kic, flush=True)


def _pixel_image(prf: np.ndarray, *, ny: int, nx: int, x0: float, y0: float) -> np.ndarray:
    c = prf.shape[0] // 2
    img = np.zeros((ny, nx))
    for j in range(ny):
        for i in range(nx):
            i0, j0 = round(c + (i - 0.5 - x0) * SUB), round(c + (j - 0.5 - y0) * SUB)
            if i0 + SUB > 0 and j0 + SUB > 0:
                img[j, i] = prf[max(j0, 0) : j0 + SUB, max(i0, 0) : i0 + SUB].sum()
    return img


def _quarter(path: Path, *, srcs: list[dict], prf_dir: str):
    with fits.open(path) as h:
        d, h0, h2 = h[1].data, h[0].header, h[2].header
        t, pix, q = d["TIME"], d["FLUX"].astype(float), d["QUALITY"]
    ny, nx = pix.shape[1:]
    wcs = WCS(h2)
    col0, row0, mod, out = h2["CRVAL1P"], h2["CRVAL2P"], h0["MODULE"], h0["OUTPUT"]
    imgs, keep = [], []
    for s in srcs:
        x, y = (float(v) for v in wcs.all_world2pix(s["ra"], s["dec"], 0))
        if np.isfinite(x) and np.isfinite(y) and -0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5:
            imgs.append(
                _pixel_image(
                    _prf_at(prf_dir, module=mod, output=out, col=col0 + x, row=row0 + y), ny=ny, nx=nx, x0=x, y0=y
                )
            )
            keep.append(s["id"])
    flat = pix.reshape(len(t), -1)
    cad = (q == 0) & np.isfinite(t)
    col = np.isfinite(flat[cad]).all(axis=0)  # a TPF's unread corner pixels are NaN in every cadence
    good = cad & np.isfinite(flat[:, col]).all(axis=1)
    return t[good], flat[good][:, col], [im.ravel()[col] for im in imgs], keep


def _flatten(t: np.ndarray, *, f: np.ndarray, mask: np.ndarray) -> np.ndarray:
    trend = np.empty_like(f)
    for k in range(len(t)):
        near = (np.abs(t - t[k]) < 0.5) & ~mask
        trend[k] = np.median(f[near]) if near.sum() > 10 else np.nan
    return f / trend


def _fold(t: np.ndarray, *, f: np.ndarray, raw: float, P: float, t0: float, dur_h: float) -> dict | None:
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]
    if len(t) < 500:
        return None
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    w = dur_h / 24.0
    inn = np.abs(ph) < 0.35 * w
    out = (np.abs(ph) > 1.0 * w) & (np.abs(ph) < 3 * w)
    if inn.sum() < 5 or out.sum() < 20:
        return None
    base = np.median(f[out])
    depth = 1e6 * (1 - np.median(f[inn]) / base)
    sig = 1e6 * 1.4826 * np.median(np.abs(f[out] / base - 1)) / np.sqrt(inn.sum())
    return {"depth": float(depth), "snr": float(depth / sig), "flux": raw}


def _classify(folds: dict, *, host: str) -> tuple[str, str | None]:
    h = folds.get(host)
    nbs = {k: v for k, v in folds.items() if k != host and v}
    best = max(nbs, key=lambda k: nbs[k]["snr"], default=None)
    hs, hd = (h["snr"], h["depth"]) if h else (math.nan, math.nan)
    if best and nbs[best]["snr"] >= SNR and nbs[best]["depth"] > 2 * max(hd, 0) and (not h or nbs[best]["snr"] > hs):
        return "neighbour", best
    return ("host", None) if h and hs >= SNR else ("none", None)


def _star(r: dict, nns: Table, prf_dir: str) -> list[dict]:
    kic = int(r["kepid"])
    sel = nns["nn_koi"] == kic
    srcs = [
        {"id": str(f), "ra": float(a), "dec": float(b), "dist": float(dd)}
        for f, a, b, dd in zip(nns["fname"][sel], nns["ra"][sel], nns["dec"][sel], nns["nn_dist"][sel], strict=False)
    ]
    host = next(str(s["id"]) for s in srcs if s["dist"] == 0)
    dist = {s["id"]: s["dist"] for s in srcs}
    qs = [_quarter(p, srcs=srcs, prf_dir=prf_dir) for p in sorted((TPFS / f"{kic:09d}").glob("*.fits.gz"))]
    qs = [x for x in qs if x[3] and host in x[3]]
    inside = sorted({k for x in qs for k in x[3]} - {host})
    rng = random.Random(SEED + kic)
    if r["role"] == "calibrate":
        jobs = [("calibrate", None, float(r["koi_period"]), float(r["koi_time0bk"]), float(r["koi_duration"]), 0.0)]
    else:
        jobs = []
        for target in ([rng.choice(inside)] if inside else []) + [host]:
            P = math.exp(rng.uniform(math.log(1.0), math.log(15.0)))
            t0 = 131.5 + rng.uniform(0, P)  # Kepler's BJD-2454833 zero point sits near the mission start
            dur = rng.uniform(2.0, 6.0)
            depth = (
                math.exp(rng.uniform(math.log(0.005), math.log(0.5)))
                if target != host
                else math.exp(rng.uniform(math.log(2e-4), math.log(2e-2)))
            )
            jobs.append(("neighbour" if target != host else "host", target, P, t0, dur, depth))
    results = []
    for kind, target, P, t0, dur, depth in jobs:
        series: dict[str, list] = {}
        for t, pix, imgs, ids in qs:
            a = np.column_stack([*imgs, np.ones(pix.shape[1])])
            base = np.linalg.lstsq(a, pix.T, rcond=None)[0]
            ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
            intr = np.abs(ph) < 0.5 * dur / 24
            p = pix
            if target in ids:
                k = ids.index(target)
                p = pix - np.outer(intr * depth * np.median(base[k]), imgs[k])
            fl = base if target not in ids else np.linalg.lstsq(a, p.T, rcond=None)[0]
            mask = np.abs(ph) < dur / 24
            for k, sid in enumerate(ids):
                med = float(np.median(fl[k]))
                if med > 0:
                    s = series.setdefault(sid, [[], [], []])
                    s[0].append(t)
                    s[1].append(_flatten(t, f=fl[k] / med, mask=mask))
                    s[2].append(med)
        folds = {
            sid: _fold(np.concatenate(v[0]), f=np.concatenate(v[1]), raw=float(np.median(v[2])), P=P, t0=t0, dur_h=dur)
            for sid, v in series.items()
        }
        cls, named = _classify(folds, host=host)
        results.append(
            {
                "koi": r["kepoi_name"],
                "kind": kind,
                "target": target if kind != "calibrate" else r["culprit"],
                "sep": dist.get(target if kind != "calibrate" else r["culprit"], math.nan),
                "P": P,
                "depth": depth,
                "cls": cls,
                "named": named,
                "best_snr": max((v["snr"] for v in folds.values() if v), default=math.nan),
                "n_src": len(series),
                "quarters": len(qs),
            }
        )
    return results


def run(prf_dir: str) -> None:
    """Inject and classify every drawn star with TPFs on disk, appending to out/inject/results.jsonl; resumable."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.jsonl"
    done = {json.loads(x)["koi"] for x in path.read_text().splitlines()} if path.exists() else set()
    nns = Table.read("data/kois-nns.fits")
    with open(path, "a") as fh:
        for r in functools.reduce(operator.iadd, _draw(), []):
            if r["kepoi_name"] not in done and (TPFS / f"{int(r['kepid']):09d}").exists():
                rows = _star(r, nns, prf_dir) or [{"koi": r["kepoi_name"], "kind": r["role"], "cls": "unmeasured"}]
                fh.write("".join(json.dumps(x) + "\n" for x in rows))
                fh.flush()
                print(r["kepoi_name"], [(x["kind"], x["cls"]) for x in rows], flush=True)


def read() -> None:
    """Print the frozen tallies."""
    with open(OUT / "results.jsonl") as fh:
        rows = [json.loads(x) for x in fh]
    cal = [r for r in rows if r["kind"] == "calibrate" and r["cls"] != "unmeasured"]
    right = sum(r["cls"] == "neighbour" and r["named"] == r["target"] for r in cal)
    print(f"calibrators measured {len(cal)}; named the table's culprit {right}")
    for kind in ("neighbour", "host"):
        det = [r for r in rows if r["kind"] == kind and r.get("best_snr", 0) >= SNR]
        print(f"{kind} injections {sum(r['kind'] == kind for r in rows)}; detected {len(det)}")
        for lo, hi in ((0, 4), (4, 8), (8, 31), (0, 31)):
            b = [r for r in det if lo <= r["sep"] < hi] if kind == "neighbour" else det
            ok = sum(r["cls"] == "neighbour" and r["named"] == r["target"] for r in b)
            wrong = sum(r["cls"] == "neighbour" and r["named"] != r["target"] for r in b)
            print(f"  sep {lo}-{hi} arcsec: n {len(b)}, right star {ok}, other neighbour {wrong}")
            if kind == "host":
                print(f"  false culprits (a neighbour named for a host signal) {wrong} of {len(b)}")
                break


if __name__ == "__main__":
    {"fetch": lambda: fetch(), "run": lambda: run(sys.argv[2]), "read": lambda: read()}[sys.argv[1]]()
