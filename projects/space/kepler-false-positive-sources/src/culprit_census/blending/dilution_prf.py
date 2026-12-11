"""Rerun dilution's aperture-fraction check with Kepler's pixel response function in place of the fitted Gaussian.
Stage fetch stores each quarter's PRF fractions in OUT_JSONL, resumable; stage score is dilution's, unchanged.
Culprit positions come from VizieR, since the ESA Gaia archive was down on 2026-11-11.
Arguments: fetch|score CENSUS_JSONL XMATCH_TXT OUT_JSONL PRF_DIR"""

import io
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from culprit_census.blending.dilution import BUDGET_S, LCS, WORKERS, _culprits, score

VIZ = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=I/355/gaiadr3&-out=Source&-out=RA_ICRS&-out=DE_ICRS&Source="
)
NUM = re.compile(r"[-+]?\d+\.\d+")

SUB = 50  # PRF samples per pixel (CDELT 0.02)


def _position(sid: str) -> tuple[str, tuple[float, float]] | None:
    with urllib.request.urlopen(VIZ + sid, timeout=120) as fh:
        rows = [ln.split("\t") for ln in fh.read().decode().splitlines() if ln and not ln.startswith("#")]
    hits = [
        (float(a), float(b))
        for a, b in (r[1:] for r in rows if len(r) == 3)
        if NUM.fullmatch(a.strip()) and NUM.fullmatch(b.strip())
    ]
    return (sid, hits[0]) if len(hits) == 1 else None


def _positions(ids: list[str]) -> dict[str, tuple[float, float]]:
    with ThreadPoolExecutor(WORKERS) as pool:
        return dict(r for r in pool.map(_position, ids) if r)


@cache
def _prfs(prf_dir: str, *, module: int, output: int) -> tuple[np.ndarray, np.ndarray]:
    with fits.open(os.path.join(prf_dir, f"kplr{module:02d}.{output}_2011265_prf.fits")) as h:
        imgs = np.array([h[i].data for i in range(1, 5)], dtype=float)
        where = np.array([(h[i].header["CRVAL1P"], h[i].header["CRVAL2P"]) for i in range(1, 5)])
    return imgs, where


def _prf_at(prf_dir: str, *, module: int, output: int, col: float, row: float) -> np.ndarray:
    imgs, where = _prfs(prf_dir, module=module, output=output)
    w = 1 / np.maximum(np.hypot(where[:, 0] - col, where[:, 1] - row), 1e-6)  # PyKE's inverse-distance blend
    p = np.tensordot(w, imgs, axes=1)
    return p / p.sum()


def _frac(prf: np.ndarray, *, xs: np.ndarray, ys: np.ndarray, x0: float, y0: float) -> float:
    c = prf.shape[0] // 2  # the PRF is centred on its middle sample
    total = 0.0
    for x, y in zip(xs, ys, strict=False):
        i0, j0 = round(c + (x - 0.5 - x0) * SUB), round(c + (y - 0.5 - y0) * SUB)
        i1, j1 = max(i0, 0), max(j0, 0)
        if i0 + SUB > 0 and j0 + SUB > 0:
            total += float(prf[j1 : j0 + SUB, i1 : i0 + SUB].sum())
    return total


def _quarter(url: str, *, pos: tuple[float, float], dist: float, prf_dir: str) -> dict | None:
    with urllib.request.urlopen(url, timeout=120) as fh:
        hdus = fits.open(io.BytesIO(fh.read()))
    mask, flfrc = hdus[2].data, hdus[1].header.get("FLFRCSAP")
    if flfrc is None or flfrc <= 0:
        return None
    ys, xs = np.nonzero(mask & 2)
    if not len(xs):
        return None
    h0, h2 = hdus[0].header, hdus[2].header
    dec0 = np.radians(h0["DEC_OBJ"])
    sep = 3600 * np.hypot((pos[0] - h0["RA_OBJ"]) * np.cos(dec0), pos[1] - h0["DEC_OBJ"])
    if abs(sep - dist) > 2:
        return None  # the position disagrees with the census separation by over 2 arcsec
    wcs = WCS(h2)
    hx, hy = (float(v) for v in wcs.all_world2pix(h0["RA_OBJ"], h0["DEC_OBJ"], 0))
    cx, cy = (float(v) for v in wcs.all_world2pix(pos[0], pos[1], 0))
    if not all(np.isfinite([hx, hy, cx, cy])):
        return None  # a WCS that cannot place either star drops the quarter, as dilution.py's NaN fraction did
    col0, row0 = h2["CRVAL1P"], h2["CRVAL2P"]  # CCD column and row of the mask's first pixel
    mod, out = h0["MODULE"], h0["OUTPUT"]
    fh_ = _frac(_prf_at(prf_dir, module=mod, output=out, col=col0 + hx, row=row0 + hy), xs=xs, ys=ys, x0=hx, y0=hy)
    fc = _frac(_prf_at(prf_dir, module=mod, output=out, col=col0 + cx, row=row0 + cy), xs=xs, ys=ys, x0=cx, y0=cy)
    return {"q": h0["QUARTER"], "flfrc": flfrc, "fhost": fh_, "fc": fc}


def _one(row: dict, *, pos: tuple[float, float], prf_dir: str) -> dict:
    kic = f"{row['kepid']:09d}"
    base = f"{LCS}/{kic[:4]}/{kic}/"
    with urllib.request.urlopen(base, timeout=120) as fh:
        names = sorted(set(re.findall(r"kplr\d+-\d+_llc\.fits", fh.read().decode())))
    quarters = [_quarter(base + n, pos=pos, dist=row["src"]["dist"], prf_dir=prf_dir) for n in names]
    return {"koi": row["koi"], "quarters": [q for q in quarters if q]}


def fetch(rows: dict, out_path: str, prf_dir: str) -> None:
    """Append one line per KOI to out_path until BUDGET_S."""
    try:
        with open(out_path) as fh:
            done = {json.loads(line)["koi"] for line in fh}
    except FileNotFoundError:
        done = set()
    todo = [r for k, r in rows.items() if k not in done]
    pos = _positions(sorted({r["src"]["gaia"].split()[-1] for r in todo})) if todo else {}
    print(f"{len(rows)} KOIs, {len(todo)} to fetch, {len(pos)} positions", flush=True)
    start, failed = time.time(), 0

    def work(row: dict) -> dict | None:
        where = pos.get(row["src"]["gaia"].split()[-1])
        if where is None or time.time() - start > BUDGET_S:
            return None
        try:
            return _one(row, pos=where, prf_dir=prf_dir)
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


def main() -> None:
    """Dispatch the stage."""
    stage, census, xmatch, out_path, prf_dir = sys.argv[1:6]
    rows, _ = _culprits(census, xmatch=xmatch)
    if stage == "fetch":
        fetch(rows, out_path, prf_dir)
    else:
        score(rows, out_path)


if __name__ == "__main__":
    main()
