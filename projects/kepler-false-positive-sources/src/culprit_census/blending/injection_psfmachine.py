"""Pixel-injection test with Kepler Bonus's extractor (probe.md, "Injection test with psfmachine"): injection_standin's
draws, eclipses, fold and rule, with each quarter's photometry from psfmachine 1.1.4 over the host's TPF and every
Kepler TPF within 90 arcsec, Gaia DR3 sources to G 19 and the FFI shape model, as Kepler Bonus ran it.
Arguments: fetch|run|read PRF_DIR; run from the probe folder in the Python 3.11 venv probe.md names"""

import functools
import json
import math
import operator
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightkurve as lk
import numpy as np
from astropy.table import Table
from astropy.wcs import WCS
from psfmachine import PACKAGEDIR, TPFMachine  # ty: ignore[unresolved-import]  # pins numpy<2: no 3.14 group

from culprit_census.blending.dilution_prf import _prf_at
from culprit_census.blending.injection_standin import (
    SEED,
    SNR,
    TPFS,
    _classify,
    _draw,
    _flatten,
    _fold,
    _pixel_image,
    _quarter,
)

NEAR_AS, G_LIMIT, BKJD = 90, 19, 2454833.0
NB, OUT = Path("data/tpf_nb"), Path("out/inject_psfm")
# psfmachine's source mask raises these on a quarter with no usable pixels; a tuple, as Python 3.11 needs parentheses
UNFITTABLE = (ZeroDivisionError, TypeError)
BUDGET_S, WORKERS = 25 * 60, 8
warnings.filterwarnings("ignore")


def _neighbour_tpfs(host: Path) -> list[Path]:
    tpf = lk.read(str(host))
    found = lk.search_targetpixelfile(
        f"{tpf.ra} {tpf.dec}", radius=NEAR_AS, mission="Kepler", cadence="long", quarter=tpf.quarter
    )
    rows = [i for i, name in enumerate(found.target_name) if name != f"kplr{tpf.targetid:09d}"]
    if not rows:
        return []
    got = found[rows].download_all(download_dir=str(NB))
    return [Path(t.path) for t in got] if got else []


def fetch() -> None:
    """Download every Kepler TPF within NEAR_AS of each drawn host's quarters, until BUDGET_S; rerun to resume."""
    start = time.time()
    NB.mkdir(parents=True, exist_ok=True)
    done = NB / "done.txt"
    seen = set(done.read_text().split()) if done.exists() else set()
    for r in functools.reduce(operator.iadd, _draw(), []):
        for p in sorted((TPFS / f"{int(r['kepid']):09d}").glob("*.fits.gz")):
            if p.name in seen:
                continue
            if time.time() - start > BUDGET_S:
                print("budget spent; rerun", flush=True)
                return
            names = [q.name for q in _neighbour_tpfs(p)]
            with done.open("a") as fh:
                fh.write(f"{p.name}\n")
            (NB / f"{p.name}.list").write_text("\n".join(names))
            print(r["kepoi_name"], p.name, len(names), flush=True)


def _collection(host: Path, *, inject: tuple | None, prf_dir: str) -> lk.TargetPixelFileCollection:
    names = (NB / f"{host.name}.list").read_text().split()
    paths = [host, *(next(NB.rglob(n)) for n in names)]
    tpfs = [lk.read(str(p)) for p in paths]
    if inject:
        ra, dec, flux, P, t0, dur, depth = inject
        for tpf in tpfs:
            h0, h2, data = tpf.hdu[0].header, tpf.hdu[2].header, tpf.hdu[1].data
            ny, nx = data["FLUX"].shape[1:]
            x, y = (float(v) for v in WCS(h2).all_world2pix(ra, dec, 0))
            if not (-0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5):
                continue
            prf = _prf_at(
                prf_dir, module=h0["MODULE"], output=h0["OUTPUT"], col=h2["CRVAL1P"] + x, row=h2["CRVAL2P"] + y
            )
            img = _pixel_image(prf, ny=ny, nx=nx, x0=x, y0=y)
            ph = ((data["TIME"] - t0 + 0.5 * P) % P) - 0.5 * P
            data["FLUX"] -= (np.abs(ph) < 0.5 * dur / 24)[:, None, None] * depth * flux * img[None]
    return lk.TargetPixelFileCollection(tpfs)


def _has_shape(p: Path) -> bool:
    h = lk.read(str(p)).hdu[0].header
    ch, q = h["CHANNEL"], h["QUARTER"]
    return Path(f"{PACKAGEDIR}/data/ffi/ch{ch:02}/Kepler_ffi_shape_model_ch{ch:02}_q{q:02}.fits").exists()


def _photometry(tpfs: lk.TargetPixelFileCollection, *, sources=None):
    m = TPFMachine.from_TPFs(tpfs, magnitude_limit=G_LIMIT, dr=3, sources=sources)
    m.fit_lightcurves(load_shape_model=True, fit_va=True, sap=False, plot=False)
    return m


def _star(r: dict) -> list[dict]:
    prf_dir = sys.argv[2]
    nns = Table.read("data/kois-nns.fits")
    kic = int(r["kepid"])
    sel = nns["nn_koi"] == kic
    srcs = [
        {"id": str(f).strip(), "ra": float(a), "dec": float(b), "dist": float(dd)}
        for f, a, b, dd in zip(nns["fname"][sel], nns["ra"][sel], nns["dec"][sel], nns["nn_dist"][sel], strict=False)
    ]
    by_gaia = {
        str(g).strip(): str(f).strip() for g, f in zip(nns["gaia_designation"][sel], nns["fname"][sel], strict=False)
    }
    host = str(next(s["id"] for s in srcs if s["dist"] == 0))
    where = {s["id"]: (s["ra"], s["dec"]) for s in srcs}
    dist = {s["id"]: s["dist"] for s in srcs}
    paths = sorted((TPFS / f"{kic:09d}").glob("*.fits.gz"))
    # injection_standin.py's quarters and in-TPF neighbours, so the seeded draws below repeat its injections exactly
    qs = [(p, _quarter(p, srcs=srcs, prf_dir=prf_dir)) for p in paths]
    qs = [(p, x) for p, x in qs if x[3] and host in x[3]]
    inside = sorted({k for _, x in qs for k in x[3]} - {host})
    qs = [(p, x) for p, x in qs if _has_shape(p)]
    rng = random.Random(SEED + kic)
    if r["role"] == "calibrate":
        jobs = [("calibrate", None, float(r["koi_period"]), float(r["koi_time0bk"]), float(r["koi_duration"]), 0.0)]
    else:
        jobs = []
        for target in ([rng.choice(inside)] if inside else []) + [host]:
            P = math.exp(rng.uniform(math.log(1.0), math.log(15.0)))
            t0 = 131.5 + rng.uniform(0, P)
            dur = rng.uniform(2.0, 6.0)
            depth = (
                math.exp(rng.uniform(math.log(0.005), math.log(0.5)))
                if target != host
                else math.exp(rng.uniform(math.log(2e-4), math.log(2e-2)))
            )
            jobs.append(("neighbour" if target != host else "host", target, P, t0, dur, depth))
    base = {}
    for p, _ in qs:
        try:
            m = _photometry(_collection(p, inject=None, prf_dir=prf_dir))
        except UNFITTABLE:
            continue
        ids = [by_gaia.get(d, d) for d in m.sources["designation"]]
        base[p] = (m.sources, ids, {i: float(np.nanmedian(m.ws_va[:, k])) for k, i in enumerate(ids)}, m)
    results = []
    for kind, target, P, t0, dur, depth in jobs:
        series: dict[str, list] = {}
        for p in base:
            sources, ids, flux, m = base[p]
            if target is not None and target in flux:
                inj = (*where[target], flux[target], P, t0, dur, depth)
                try:
                    m = _photometry(_collection(p, inject=inj, prf_dir=prf_dir), sources=sources.copy())
                except UNFITTABLE:
                    continue
                ids = [by_gaia.get(d, d) for d in m.sources["designation"]]
            t = np.asarray(m.time) - BKJD
            ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
            mask = np.abs(ph) < dur / 24
            for k, sid in enumerate(ids):
                f = np.asarray(m.ws_va[:, k], dtype=float)
                med = float(np.nanmedian(f))
                if med > 0:
                    s = series.setdefault(sid, [[], [], []])
                    s[0].append(t)
                    s[1].append(_flatten(t, f=f / med, mask=mask))
                    s[2].append(med)
        folds = {
            sid: _fold(np.concatenate(v[0]), f=np.concatenate(v[1]), raw=float(np.median(v[2])), P=P, t0=t0, dur_h=dur)
            for sid, v in series.items()
        }
        cls, named = _classify(folds, host=host)
        tgt = target if kind != "calibrate" else r["culprit"]
        results.append(
            {
                "koi": r["kepoi_name"],
                "kind": kind,
                "target": tgt,
                "sep": dist.get(tgt, math.nan),
                "P": P,
                "depth": depth,
                "cls": cls,
                "named": named,
                "best_snr": max((v["snr"] for v in folds.values() if v), default=math.nan),
                "n_src": len(series),
                "quarters": len(base),
                "dropped": len(qs) - len(base),
            }
        )
    return results or [{"koi": r["kepoi_name"], "kind": r["role"], "cls": "unmeasured"}]


def run() -> None:
    """Extract, inject and classify every drawn star whose neighbour TPFs are fetched; resumable."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.jsonl"
    done = {json.loads(x)["koi"] for x in path.read_text().splitlines()} if path.exists() else set()
    fetched = set((NB / "done.txt").read_text().split())
    todo = [
        r
        for r in functools.reduce(operator.iadd, _draw(), [])
        if r["kepoi_name"] not in done
        and all(p.name in fetched for p in (TPFS / f"{int(r['kepid']):09d}").glob("*.fits.gz"))
    ]
    with ProcessPoolExecutor(WORKERS) as pool, open(path, "a") as fh:
        for rows in pool.map(_star, todo):
            fh.write("".join(json.dumps(x) + "\n" for x in rows))
            fh.flush()
            print(rows[0]["koi"], [(x["kind"], x["cls"]) for x in rows], flush=True)


def read() -> None:
    """Print injection_standin.py's frozen tallies for this extractor."""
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
    {"fetch": fetch, "run": run, "read": read}[sys.argv[1]]()
