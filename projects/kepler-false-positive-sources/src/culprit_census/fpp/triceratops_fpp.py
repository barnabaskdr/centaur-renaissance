"""False-positive probability of the vetted candidates, frozen in probe.md: TRICERATOPS on each culprit's light curve,
taken as undiluted since the census put the eclipse on it. Resumable: candidates in OUT_JSONL are skipped. trilegal
runs one field at a time, since concurrent jobs make TRILEGAL return nothing.
Arguments: VETTING_TXT CENSUS_JSONL GAIA_CSV OUT_JSONL [KOI…] | controls CONTROLS VET_OUT CENSUS_OUT | trilegal"""

import csv
import io
import itertools
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import lightkurve
import numpy as np
import scipy.integrate
import truststore
from astropy.io import fits
from astroquery.exceptions import RemoteServiceError

truststore.inject_into_ssl()  # TRILEGAL's server omits its intermediate certificate; the OS store resolves it
# pytransit 2.2, pinned by triceratops, imports the removed name
setattr(scipy.integrate, "trapz", scipy.integrate.trapezoid)  # noqa: B010 the removed name is unknown to ty
from pandas import read_csv  # noqa: E402 - must follow the scipy alias above
from triceratops.funcs import query_TRILEGAL  # noqa: E402 - must follow the scipy alias above
from triceratops.triceratops import target  # noqa: E402 - must follow the scipy alias above

GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
NEA = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
KBONUS = "https://archive.stsci.edu/hlsps/kbonus-bkg/lcs"
N_DRAWS, SEED = 1_000_000, 20261113
WINDOW = 2.5  # transit durations either side of mid-transit kept in the fit
VALIDATED, LIKELY = 0.015, 0.5  # Giacalone et al. 2021's FPP lines; NFPP is zero here by construction
WORK = "work/work_fpp"
TRILEGAL_TRIES, TRILEGAL_WAIT_S = 3, 1200  # the server queues jobs; triceratops itself waits only 50 s
N_CONTROLS, MIN_SNR = 10, 10.0  # confirmed planets whose own fold is clear, as the FPP reference


def _tap(url: str, *, query: str) -> list[dict]:
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode()
    for wait in (30, 120, 600, 0):
        try:
            with urllib.request.urlopen(url, data=data, timeout=300) as r:
                return list(csv.DictReader(io.StringIO(r.read().decode())))
        except urllib.error.HTTPError as err:
            if err.code != 429 or not wait:
                raise
            time.sleep(wait)  # Gaia's archive rate-limits bursts with 429
    raise RuntimeError("unreachable")


def _lc(fname: str) -> str:
    sid = fname.split("-")[-1]
    out = f"{WORK}/{fname}.fits"
    if not os.path.exists(out):
        url = f"{KBONUS}/{sid[:4]}/{sid}/hlsp_kbonus-bkg_kepler_kepler_{fname}_kepler_v1.0_lc.fits"
        subprocess.run(["curl", "-sf", "--max-time", "300", "-o", out, url], check=True)
    return out


def _window(fn: str, *, P: float, t0: float, dur_h: float) -> tuple[np.ndarray, np.ndarray, float]:
    d = fits.open(fn)[1].data
    t, f, q = d["TIME"], d["PSF_FLAT_FLUX"], d["SAP_QUALITY"]
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
    ph = ((t[ok] - t0 + 0.5 * P) % P) - 0.5 * P
    w = dur_h / 24.0
    keep = np.abs(ph) < WINDOW * w
    out = keep & (np.abs(ph) > w)
    base = np.median(f[ok][out])
    return ph[keep], f[ok][keep] / base, float(1.4826 * np.median(np.abs(f[ok][out] / base - 1)))


def _trilegal(koi: str, *, ra: float, dec: float) -> str:
    fname = f"{WORK}/{koi}_TRILEGAL.csv"
    for _ in range(TRILEGAL_TRIES):
        if os.path.exists(fname):
            return fname
        url = query_TRILEGAL(ra, dec, verbose=0)
        end = time.time() + TRILEGAL_WAIT_S
        while url and time.time() < end:
            time.sleep(20)
            try:
                text = urllib.request.urlopen(url, timeout=120).read().decode()
            except OSError:
                continue
            if text.rstrip().endswith("#TRILEGAL normally terminated"):
                read_csv(io.StringIO(text), sep=r"\s+").to_csv(fname)
                break
    if not os.path.exists(fname):
        raise RuntimeError(f"TRILEGAL gave no population for {koi}")
    return fname


def _positions(vet: str, *, census: str) -> dict[str, dict]:
    fname = f"{WORK}/{os.path.basename(vet)}.positions.csv"
    if not os.path.exists(fname):
        with open(vet) as fh:
            culprits = {tuple(ln.split()[:2]) for ln in fh if ln.rstrip().endswith("-> candidate")}
        with open(census) as fh:
            ids = sorted({s["gaia"].split()[-1] for ln in fh for rec in [json.loads(ln)] for s in rec["srcs"]
                          if (rec["koi"], s["fname"]) in culprits and s.get("gaia")})  # fmt: skip
        query = f"SELECT source_id, ra, dec, parallax FROM gaiadr3.gaia_source WHERE source_id IN ({','.join(ids)})"
        with open(fname, "w") as f:
            w = csv.DictWriter(f, fieldnames=["source_id", "ra", "dec", "parallax"])
            w.writeheader()
            w.writerows(_tap(GAIA, query=query))
    return {r["source_id"]: r for r in csv.DictReader(open(fname))}


def prefetch(vet: str, *, census: str) -> None:
    """Fetch each candidate field's TRILEGAL population in turn, before the parallel runs."""
    os.makedirs(WORK, exist_ok=True)
    where = _positions(vet, census=census)
    with open(vet) as fh:
        culprits = {(ln.split()[0], ln.split()[1]) for ln in fh if ln.rstrip().endswith("-> candidate")}
    with open(census) as fh:
        for line in fh:
            rec = json.loads(line)
            for s in rec["srcs"]:
                if (rec["koi"], s["fname"]) in culprits:
                    pos = where[s["gaia"].split()[-1]]
                    try:
                        print(rec["koi"], _trilegal(rec["koi"], ra=float(pos["ra"]), dec=float(pos["dec"])), flush=True)
                    except RuntimeError as err:
                        print(rec["koi"], err, flush=True)


def controls(path: str, *, vet_out: str, census_out: str) -> None:
    """Draw the seeded confirmed-planet controls and write them in the candidate files' shapes."""
    with open(path) as fh:
        ok = [
            c
            for c in json.load(fh)
            if c["srcs"] and c["srcs"][0].get("snr", 0) >= MIN_SNR and c["srcs"][0].get("depth", 0) > 0
        ]
    pick = random.Random(SEED).sample(sorted(ok, key=lambda c: c["koi"]), N_CONTROLS)
    with open(vet_out, "w") as v, open(census_out, "w") as c:
        for p in pick:
            v.write(f"{p['koi']} {p['srcs'][0]['fname']} control -> candidate\n")
            c.write(json.dumps(p) + "\n")


def main() -> None:
    """Run TRICERATOPS on each candidate culprit and append its FPP, NFPP and call to OUT_JSONL."""
    vet, census, gaia_csv, out = sys.argv[1:5]
    only = set(sys.argv[5:])
    with open(vet) as fh:
        cands = [ln.split()[:2] for ln in fh if ln.rstrip().endswith("-> candidate")]
    cands = [c for c in cands if not only or c[0] in only]
    done = (
        {r["koi"] for r in map(json.loads, Path(out).read_text().splitlines()) if "error" not in r}
        if os.path.exists(out)
        else set()
    )
    os.makedirs(WORK, exist_ok=True)
    src = {}
    with open(census) as fh:
        for line in fh:
            rec = json.loads(line)
            for s in rec["srcs"]:
                src[(rec["koi"], s["fname"])] = (rec["kepid"], s)
    where = _positions(vet, census=census)
    with open(gaia_csv) as fh:
        gp = {r["source_id"]: r for r in csv.DictReader(fh)}
    kois = ",".join(f"'{k}'" for k, _ in cands)
    eph = {r["kepoi_name"]: r for r in _tap(NEA, query="SELECT kepoi_name, koi_period, koi_time0bk, koi_duration "
                                            f"FROM cumulative WHERE kepoi_name IN ({kois})")}  # fmt: skip
    for koi, culprit in cands:
        if koi in done:
            continue
        try:
            row = _one(koi, culprit=culprit, src=src, gp=gp, eph=eph, where=where)
        except (OSError, RuntimeError, ValueError, IndexError, RemoteServiceError) as err:
            row = {"koi": koi, "culprit": culprit, "error": f"{type(err).__name__}: {err}"[:300]}
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def _one(koi: str, *, culprit: str, src: dict, gp: dict, eph: dict, where: dict) -> dict:
    clock = [time.time()]
    kepid, s = src[(koi, culprit)]
    gid = s["gaia"].split()[-1]
    pos = where[gid]
    e = eph[koi]
    P, t0, dur = float(e["koi_period"]), float(e["koi_time0bk"]), float(e["koi_duration"])
    quarter = int(lightkurve.search_targetpixelfile(f"KIC {kepid}", mission="Kepler").table["mission"][0][-2:])
    tri = _trilegal(koi, ra=float(pos["ra"]), dec=float(pos["dec"]))
    clock.append(time.time())
    tr = target(ID=kepid, sectors=np.array([quarter]), mission="Kepler", lightkurve_cache_dir=WORK,
                trilegal_fname=tri, ra=float(pos["ra"]), dec=float(pos["dec"]))  # fmt: skip
    tr.calc_depths(tdepth=s["depth"] * 1e-6)
    st = tr.stars
    st["fluxratio"] = 0.0
    st["tdepth"] = 0.0
    st.loc[0, "fluxratio"], st.loc[0, "tdepth"] = 1.0, s["depth"] * 1e-6
    g = gp.get(gid, {})
    for col, val in (
        ("rad", g.get("radius_gspphot", "")),
        ("Teff", g.get("teff_gspphot", "")),
        ("mass", g.get("mass_flame", "") or g.get("radius_gspphot", "")),
        ("plx", pos["parallax"]),
    ):
        if not np.isfinite(st.loc[0, col]) and val:
            st.loc[0, col] = float(val)
    if st.loc[0, ["mass", "rad", "Teff", "plx"]].isna().any():
        raise ValueError("no mass, radius, Teff or parallax in TIC or Gaia")  # calc_probs would give a flat 0.8
    ph, flux, err = _window(_lc(culprit), P=P, t0=t0, dur_h=dur)
    clock.append(time.time())
    np.random.seed(SEED)
    tr.calc_probs(time=ph, flux_0=flux, flux_err_0=err, P_orb=P, filt="Vis", N=N_DRAWS, verbose=0,
                  exptime=0.0204)  # fmt: skip
    clock.append(time.time())
    fpp, nfpp = float(tr.FPP), float(tr.NFPP)
    call = "validated" if fpp < VALIDATED else "likely planet" if fpp < LIKELY else "likely false positive"
    return {"koi": koi, "culprit": culprit, "tic": int(st.loc[0, "ID"]), "fpp": fpp, "nfpp": nfpp, "call": call,
            "degenerate": bool(tr.FPP_degenerate), "quarter": quarter, "points": len(ph),
            "seconds": [round(b - a) for a, b in itertools.pairwise(clock)]}  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "controls":
        controls(sys.argv[2], vet_out=sys.argv[3], census_out=sys.argv[4])
    elif sys.argv[1] == "trilegal":
        prefetch(sys.argv[2], census=sys.argv[3])
    else:
        main()
