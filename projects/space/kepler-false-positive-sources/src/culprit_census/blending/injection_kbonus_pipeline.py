"""Fourth pixel-injection test (probe.md, "Injection test with Kepler Bonus's pipeline"): injection_batches' channel
batches and sparse fit, each quarter fitted as Kepler Bonus's tpf_stack_run notebook does (its config, the mission
background pixels, the FFI shape model, four smoothed CBVs in the time model), on fresh draws of hosts and calibrators.
Arguments: fetch|run|read|check KOI; run from the probe folder in the Python 3.11 venv probe.md names"""

import concurrent.futures
import csv
import json
import math
import random
import shutil
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import fitsio  # ty: ignore[unresolved-import]  # only in the Python 3.11 venv
import httpx
import lightkurve as lk
import numpy as np
import psfmachine as pm  # ty: ignore[unresolved-import]  # only in the Python 3.11 venv
from astropy.io import fits
from astropy.table import Table

from culprit_census.blending import injection_batches as ib
from culprit_census.blending import injection_psfmachine as ip
from culprit_census.blending.injection_standin import NAME, TPF, _classify, _flatten, _fold, _get, _quarter

SEED_HOST, SEED_CAL, N_HOSTS, N_CAL, N_Q = 20261207, 20261208, 60, 20, 4
OLD_SEED, DEV_ONLY = 20261111, 11446443  # the voided runs' seed (hosts; +1 calibrators), and KOI-1, never drawn
DATA, PRF = Path("dl/data"), "dl/prf"
TPFS, CACHE, BKG, OUT = Path("dl/tpf"), Path("dl/tpf_batch"), Path("dl/bkg"), Path("out/inject_kbonus")
BKG_URL = "https://archive.stsci.edu/missions/kepler/bkg/{}/kplr{:02d}{}-{}_bkg.fits.gz"
# tpf_stack_run.ipynb's config (github.com/jorgemarpa/KBonus); it then calls fit_model(fit_va=True)
INIT = dict(magnitude_limit=19, dr=3, apply_focus_mask=True, limit_radius=24, n_r_knots=10, n_phi_knots=15,
            time_nknots=7, time_resolution=50, time_radius=9, rmin=1, rmax=16, cartesian_knot_spacing="linear",
            renormalize_tpf_bkg=True)  # fmt: skip
TIME_MODEL = dict(bin_method="bin", poly_order=3, segments=False, focus=False, focus_exptime=50, pca_ncomponents=0,
                  pca_smooth_time_scale=0.02, positions=False)  # fmt: skip
N_CBV, CBV_KNOT_DAYS, BKG_ROWS = 4, 1, 50  # the notebook's CBV count, spline knot spacing and background row margin


def _draw() -> tuple[list[dict], list[dict]]:
    with open(DATA / "cumulative.csv") as fh:
        cum = {r["kepoi_name"]: r for r in csv.DictReader(fh)}
    nns = Table.read(DATA / "kois-nns.fits")
    hosts = {int(k) for k, d in zip(nns["nn_koi"], nns["nn_dist"], strict=False) if d > 0}
    with open("out/controls300_classify.txt") as fh:
        ok = [ln.split()[1] for ln in fh if "-> host" in ln]
    ok = sorted(k for k in ok if int(cum[k]["kepid"]) in hosts and int(cum[k]["kepid"]) != DEV_ONLY)
    same = {}
    with open("out/census_all_xmatch.txt") as fh:
        for line in fh:
            p = [x.strip() for x in line.split("|")]
            if len(p) > 7 and p[0].startswith("K") and p[7].startswith("same") and p[1].startswith(("kic-", "gaia-")):
                same[p[0]] = p[1]
    used = set(random.Random(OLD_SEED).sample(ok, N_HOSTS))
    used |= set(random.Random(OLD_SEED + 1).sample(sorted(same), N_CAL))
    fresh_ok, fresh_same = [k for k in ok if k not in used], [k for k in sorted(same) if k not in used]
    ctrl = [cum[k] | {"role": "inject"} for k in random.Random(SEED_HOST).sample(fresh_ok, N_HOSTS)]
    cal = [
        cum[k] | {"role": "calibrate", "culprit": same[k]} for k in random.Random(SEED_CAL).sample(fresh_same, N_CAL)
    ]
    return ctrl, cal


def _host_tpfs(r: dict) -> list[Path]:
    kic = f"{int(r['kepid']):09d}"
    d = TPFS / kic
    if len(list(d.glob("*.fits.gz"))) < N_Q:
        names = sorted(set(NAME.findall(_get(TPF.format(kic[:4], kic)).decode())))
        d.mkdir(parents=True, exist_ok=True)
        for n in random.Random(SEED_HOST + int(kic)).sample(names, min(N_Q, len(names))):
            if not (d / n).exists():
                (d / f"{n}.part").write_bytes(_get(TPF.format(kic[:4], kic) + n))
                (d / f"{n}.part").replace(d / n)
    return [p for p in sorted(d.glob("*.fits.gz")) if ip._has_shape(p)]


# The channel's mission background pixels for the host's quarter; the file stamp is the TPF's.
def _bkg(host: Path) -> Path:
    h = fits.getheader(host)
    stamp = host.name.split("-")[1].split("_")[0]
    f = BKG / f"kplr{h['MODULE']:02d}{h['OUTPUT']}-{stamp}_bkg.fits.gz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        part = Path(f"{f}.{time.time_ns()}.part")  # two stars on one channel and quarter may fetch it at once
        url = BKG_URL.format(stamp[:4], h["MODULE"], h["OUTPUT"], stamp)
        with httpx.stream("GET", url, timeout=600, follow_redirects=True) as resp, part.open("wb") as fh:
            resp.raise_for_status()
            for chunk in resp.iter_bytes(1 << 20):
                fh.write(chunk)
        part.replace(f)
    return f


def _photometry(tpfs: lk.TargetPixelFileCollection, *, bkg: Path, sources=None):
    m = pm.TPFMachine.from_TPFs(tpfs, sources=sources, **INIT)
    pix = fitsio.read(str(bkg), columns=["RAWY", "RAWX"], ext=2)
    data = fitsio.read(str(bkg), columns=["CADENCENO", "FLUX"], ext=1)
    cadenceno = m.tpfs[0].cadenceno[np.isin(m.tpfs[0].time.jd, m.time)]
    rows = (pix["RAWY"] > m.row.min() - BKG_ROWS) & (pix["RAWY"] < m.row.max() + BKG_ROWS)
    flux = data["FLUX"][np.isin(data["CADENCENO"], cadenceno)][:, rows]
    m.remove_background_model(data_augment={"row": pix["RAWY"][rows], "column": pix["RAWX"][rows], "flux": flux})
    m.load_shape_model()
    t0 = m.tpfs[0]
    cbv = lk.download_kepler_cbvs(mission="Kepler", quarter=t0.quarter, module=t0.module, output=t0.output)
    keep = np.isin(np.asarray(cbv["CADENCENO"]), cadenceno)
    vec = np.vstack([np.asarray(cbv[f"VECTOR_{i}"])[keep] for i in range(1, N_CBV + 1)])
    knots = int((m.time.max() - m.time.min()) / CBV_KNOT_DAYS)
    s = pm.utils.bspline_smooth(vec, x=m.time, do_segments=True, n_knots=knots)
    m.build_time_model(**TIME_MODEL, other_vectors=(s - s.mean()) / (s.max() - s.mean()))
    m.fit_model(fit_va=True)
    return m


# _add reads only these, so dropping the fitted machine before the injected refit halves the peak memory.
def _light(m) -> SimpleNamespace:
    return SimpleNamespace(time=np.asarray(m.time), ws_va=np.asarray(m.ws_va), sources=m.sources.copy())


def _jobs(r: dict, *, host: str, inside: list[str]) -> list[tuple]:
    if r["role"] == "calibrate":
        return [("calibrate", None, float(r["koi_period"]), float(r["koi_time0bk"]), float(r["koi_duration"]), 0.0)]
    rng, jobs = random.Random(SEED_HOST + int(r["kepid"])), []
    for target in ([rng.choice(inside)] if inside else []) + [host]:
        P = math.exp(rng.uniform(math.log(1.0), math.log(15.0)))
        t0 = 131.5 + rng.uniform(0, P)
        dur = rng.uniform(2.0, 6.0)
        lo, hi = (0.005, 0.5) if target != host else (2e-4, 2e-2)
        depth = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        jobs.append(("neighbour" if target != host else "host", target, P, t0, dur, depth))
    return jobs


def _add(series: dict, *, m, ids: list[str], P: float, t0: float, dur: float) -> None:
    t = np.asarray(m.time) - ip.BKJD
    mask = np.abs(((t - t0 + 0.5 * P) % P) - 0.5 * P) < dur / 24
    for k, sid in enumerate(ids):
        f = np.asarray(m.ws_va[:, k], dtype=float)
        med = float(np.nanmedian(f))
        if med > 0:
            s = series.setdefault(sid, [[], [], []])
            s[0].append(t)
            s[1].append(_flatten(t, f=f / med, mask=mask))
            s[2].append(med)


def _star(r: dict) -> list[dict]:
    kic, d = int(r["kepid"]), CACHE / r["kepid"]
    ip.NB = d
    nns = Table.read(DATA / "kois-nns.fits")
    sel = nns["nn_koi"] == kic
    srcs = [
        {"id": str(f).strip(), "ra": float(a), "dec": float(b), "dist": float(dd)}
        for f, a, b, dd in zip(nns["fname"][sel], nns["ra"][sel], nns["dec"][sel], nns["nn_dist"][sel], strict=False)
    ]
    gaia = {
        str(g).strip(): str(f).strip() for g, f in zip(nns["gaia_designation"][sel], nns["fname"][sel], strict=False)
    }
    host = str(next(s["id"] for s in srcs if s["dist"] == 0))
    where, dist = {s["id"]: (s["ra"], s["dec"]) for s in srcs}, {s["id"]: s["dist"] for s in srcs}
    qs = [(p, _quarter(p, srcs=srcs, prf_dir=PRF)[3]) for p in _host_tpfs(r)]
    qs = [(p, ids) for p, ids in qs if ids and host in ids]
    jobs = _jobs(r, host=host, inside=sorted({k for _, ids in qs for k in ids} - {host}))
    series, fitted = [{} for _ in jobs], 0
    for p, _ in qs:
        bkg = _bkg(p)
        try:
            m = _light(_photometry(ip._collection(p, inject=None, prf_dir=PRF), bkg=bkg))
        except ip.UNFITTABLE:
            bkg.unlink()
            continue
        fitted += 1
        ids = [gaia.get(g, g) for g in m.sources["designation"]]
        flux = {i: float(np.nanmedian(m.ws_va[:, k])) for k, i in enumerate(ids)}
        for (_, target, P, t0, dur, depth), s in zip(jobs, series, strict=True):
            mj, idj = m, ids
            if target in flux:
                inj = (*where[target], flux[target], P, t0, dur, depth)
                try:
                    mj = _light(
                        _photometry(ip._collection(p, inject=inj, prf_dir=PRF), bkg=bkg, sources=m.sources.copy())
                    )
                except ip.UNFITTABLE:
                    continue
                idj = [gaia.get(g, g) for g in mj.sources["designation"]]
            _add(s, m=mj, ids=idj, P=P, t0=t0, dur=dur)
        bkg.unlink()
    results = []
    for (kind, target, P, t0, dur, depth), s in zip(jobs, series, strict=True):
        folds = {
            sid: _fold(np.concatenate(v[0]), f=np.concatenate(v[1]), raw=float(np.median(v[2])), P=P, t0=t0, dur_h=dur)
            for sid, v in s.items()
        }
        cls, named = _classify(folds, host=host)
        tgt = target if kind != "calibrate" else r["culprit"]
        results.append({
            "koi": r["kepoi_name"], "kind": kind, "target": tgt, "sep": dist.get(tgt, math.nan), "P": P,
            "depth": depth, "cls": cls, "named": named,
            "best_snr": max((v["snr"] for v in folds.values() if v), default=math.nan),
            "n_src": len(s), "quarters": fitted, "dropped": len(qs) - fitted, "pipeline": "kbonus",
        })  # fmt: skip
    shutil.rmtree(d)
    return results or [{"koi": r["kepoi_name"], "kind": r["role"], "cls": "unmeasured"}]


def _order() -> list[dict]:
    path = OUT / "results.jsonl"
    done = {json.loads(x)["koi"] for x in path.read_text().splitlines()} if path.exists() else set()
    ctrl, cal = _draw()
    return [r for r in cal + ctrl if r["kepoi_name"] not in done]


def _fetch_star(r: dict) -> None:
    d = CACHE / r["kepid"]
    d.mkdir(parents=True, exist_ok=True)
    for p in _host_tpfs(r):
        lst = d / f"{p.name}.list"
        if not lst.exists():
            lst.write_text("\n".join(ib._batch(p, d=d)))


def fetch() -> None:
    """Download host TPFs and batches of the unfitted stars in run order, to BUDGET_S or FETCH_GB; rerun resumes."""
    start = time.time()
    socket.setdefaulttimeout(300)  # lightkurve's MAST queries set none; one hung an SSL read for over an hour
    for r in _order():
        used = sum(f.stat().st_size for f in CACHE.rglob("*.fits.gz")) / 1e9 if CACHE.exists() else 0.0
        if time.time() - start > ip.BUDGET_S or used > ib.FETCH_GB:
            print(f"stopped at {r['kepoi_name']}; {used:.1f} GB cached", flush=True)
            return
        try:
            _fetch_star(r)
        except TimeoutError as err:
            print(f"stopped at {r['kepoi_name']}: {err}", flush=True)
            return
        print(r["kepoi_name"], "fetched", flush=True)


def _ready(r: dict) -> bool:
    d = TPFS / f"{int(r['kepid']):09d}"
    return d.exists() and all((CACHE / r["kepid"] / f"{p.name}.list").exists() for p in _host_tpfs(r))


def run() -> None:
    """Fit, inject and classify one round of STARS_AT_ONCE fetched stars, in run order; rerun for the next round."""
    OUT.mkdir(parents=True, exist_ok=True)
    ready = [r for r in _order() if _ready(r)][: ib.STARS_AT_ONCE]
    with concurrent.futures.ProcessPoolExecutor(ib.STARS_AT_ONCE) as pool, open(OUT / "results.jsonl", "a") as fh:
        for rows in pool.map(_star, ready):
            fh.write("".join(json.dumps(x) + "\n" for x in rows))
            fh.flush()
            print(rows[0]["koi"], [(x["kind"], x["cls"]) for x in rows], flush=True)


def check(*, koi: str) -> None:
    """Fit one quarter of one KOI with the pipeline and print its source count, cadences and time."""
    with open(DATA / "cumulative.csv") as fh:
        r = next(x for x in csv.DictReader(fh) if x["kepoi_name"] == koi)
    _fetch_star(r)
    ip.NB = CACHE / r["kepid"]
    p, start = _host_tpfs(r)[0], time.time()
    m = _photometry(ip._collection(p, inject=None, prf_dir=PRF), bkg=_bkg(p))
    print(f"{koi} {p.name}: {len(m.sources)} sources, {m.nt} cadences, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    ip.OUT = OUT
    {"fetch": fetch, "run": run, "read": ip.read, "check": lambda: check(koi=sys.argv[2])}[sys.argv[1]]()
