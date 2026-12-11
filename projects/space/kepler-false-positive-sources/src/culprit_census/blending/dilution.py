"""Test whether each neighbour culprit can supply its KOI's depth through the host's Kepler aperture, per probe.md.
Stage fetch stores each quarter's aperture fraction in OUT_JSONL, resumable; stage score applies the rule.
Arguments: fetch|score CENSUS_JSONL XMATCH_TXT OUT_JSONL"""

import csv
import io
import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

LCS = "https://archive.stsci.edu/missions/kepler/lightcurves"
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
BUDGET_S = 25 * 60
WORKERS = 8
SIGMAS = np.linspace(0.3, 3.0, 55)  # pixels; the Gaussian stand-in for the PRF is fitted to FLFRCSAP per quarter
SET_ASIDE = {"K03006.01"}  # a catalogued parent 34 arcsec away, see probe.md
MIN_PASS = 200  # the first kill criterion's floor on new identifications
WEAK_BAND = 30.0  # a calibrator band wider than this factor leaves the check uninformative
ERF = np.vectorize(math.erf)


def _culprits(census: str, *, xmatch: str) -> tuple[dict, dict]:
    cls, culprit = {}, {}
    with open(xmatch) as fh:
        for line in fh:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) > 7 and parts[0].startswith("K"):
                cls[parts[0]], culprit[parts[0]] = parts[7].split(":")[0], parts[1]
    rows = {}
    with open(census) as fh:
        for line in fh:
            r = json.loads(line)
            if cls.get(r["koi"]) in ("none", "same") and r["koi"] not in SET_ASIDE:
                src = next((s for s in r["srcs"] if s["fname"] == culprit[r["koi"]]), None)
                host = next((s for s in r["srcs"] if s["dist"] == 0), None)
                if src and host and "depth" in src and "depth" in host and src.get("gaia"):
                    rows[r["koi"]] = r | {"src": src, "host": host, "cls": cls[r["koi"]]}
    return rows, cls


def _positions(ids: list[str]) -> dict[str, tuple[float, float]]:
    out = {}
    for i in range(0, len(ids), 500):
        q = "SELECT source_id,ra,dec FROM gaiadr3.gaia_source WHERE source_id IN (" + ",".join(ids[i : i + 500]) + ")"
        body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}).encode()
        with urllib.request.urlopen(GAIA, data=body, timeout=170) as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh)):
                out[r["source_id"]] = (float(r["ra"]), float(r["dec"]))
    return out


def _frac(xs: np.ndarray, *, ys: np.ndarray, x0: float, y0: float, sigma: float) -> float:
    s = sigma * math.sqrt(2)
    fx = 0.5 * (ERF((xs + 0.5 - x0) / s) - ERF((xs - 0.5 - x0) / s))
    fy = 0.5 * (ERF((ys + 0.5 - y0) / s) - ERF((ys - 0.5 - y0) / s))
    return float((fx * fy).sum())


def _quarter(url: str, *, pos: tuple[float, float]) -> dict | None:
    with urllib.request.urlopen(url, timeout=120) as fh:
        hdus = fits.open(io.BytesIO(fh.read()))
    mask, flfrc = hdus[2].data, hdus[1].header.get("FLFRCSAP")
    if flfrc is None or flfrc <= 0:
        return None
    ys, xs = np.nonzero(mask & 2)
    if not len(xs):
        return None
    wcs = WCS(hdus[2].header)
    hx, hy = wcs.all_world2pix(hdus[0].header["RA_OBJ"], hdus[0].header["DEC_OBJ"], 0)
    cx, cy = wcs.all_world2pix(pos[0], pos[1], 0)
    sigma = float(min(SIGMAS, key=lambda s: abs(_frac(xs, ys=ys, x0=float(hx), y0=float(hy), sigma=float(s)) - flfrc)))
    fc = _frac(xs, ys=ys, x0=float(cx), y0=float(cy), sigma=sigma)
    return {"q": hdus[0].header["QUARTER"], "flfrc": flfrc, "sigma": sigma, "fc": fc}


def _one(row: dict, *, pos: tuple[float, float]) -> dict:
    kic = f"{row['kepid']:09d}"
    base = f"{LCS}/{kic[:4]}/{kic}/"
    with urllib.request.urlopen(base, timeout=120) as fh:
        names = sorted(set(re.findall(r"kplr\d+-\d+_llc\.fits", fh.read().decode())))
    quarters = [_quarter(base + n, pos=pos) for n in names]
    return {"koi": row["koi"], "quarters": [q for q in quarters if q]}


def fetch(rows: dict, out_path: str) -> None:
    """Append one line per KOI to out_path until BUDGET_S."""
    try:
        with open(out_path) as fh:
            done = {json.loads(line)["koi"] for line in fh}
    except FileNotFoundError:
        done = set()
    todo = [r for k, r in rows.items() if k not in done]
    pos = _positions(sorted({r["src"]["gaia"].split()[-1] for r in todo}))
    print(f"{len(rows)} KOIs, {len(todo)} to fetch, {len(pos)} positions", flush=True)
    start, failed = time.time(), 0

    def work(row: dict) -> dict | None:
        where = pos.get(row["src"]["gaia"].split()[-1])
        if where is None or time.time() - start > BUDGET_S:
            return None
        try:
            return _one(row, pos=where)
        except OSError as err:
            print(f"⚠️ {row['koi']}: {err}", flush=True)
            return None

    with open(out_path, "a") as out, ThreadPoolExecutor(WORKERS) as pool:
        for res in pool.map(work, todo):
            if res:
                out.write(json.dumps(res) + "\n")
                out.flush()
            else:
                failed += 1
    print(f"left for the next run {failed}", flush=True)


def score(rows: dict, out_path: str) -> None:
    """Print the calibrator band and the unnamed culprits inside it."""
    ratio = {}
    with open(out_path) as fh:
        for line in fh:
            r = json.loads(line)
            row, qs = rows[r["koi"]], r["quarters"]
            if qs and row["src"]["flux"] > 0 and row["host"]["flux"] > 0 and row["koi_depth"] > 0:
                src, host = row["src"], row["host"]
                pred = [src["depth"] * q["fc"] * src["flux"] / (host["flux"] * q["flfrc"]) for q in qs]
                if float(np.median(pred)) > 0:
                    ratio[r["koi"]] = math.log10(float(np.median(pred)) / row["koi_depth"])
    cal = np.array([v for k, v in ratio.items() if rows[k]["cls"] == "same"])
    new = {k: v for k, v in ratio.items() if rows[k]["cls"] == "none"}
    lo, hi = np.percentile(cal, [5, 95])
    width = 10 ** (hi - lo)
    inside = sum(lo <= v <= hi for v in new.values())
    print(
        f"calibrators {len(cal)}: median predicted/catalogue {10 ** np.median(cal):.2f}, band {10**lo:.2f}-{10**hi:.2f}"
    )
    print(f"unnamed {len(new)}: median {10 ** np.median(list(new.values())):.2f}; inside the band {inside}")
    print(f"below {sum(v < lo for v in new.values())}, above {sum(v > hi for v in new.values())}")
    print("band too wide, check uninformative" if width > WEAK_BAND else f"band width factor {width:.1f}")
    print(f"first kill criterion {'fires' if inside < MIN_PASS else 'does not fire'} at a floor of {MIN_PASS}")
    for k, v in sorted(new.items()):
        print(f"{k} {rows[k]['src']['fname']} predicted/catalogue {10**v:.3g} {'in' if lo <= v <= hi else 'out'}")


def main() -> None:
    """Dispatch the stage."""
    stage, census, xmatch, out_path = sys.argv[1:5]
    rows, _ = _culprits(census, xmatch=xmatch)
    (fetch if stage == "fetch" else score)(rows, out_path)


if __name__ == "__main__":
    main()
