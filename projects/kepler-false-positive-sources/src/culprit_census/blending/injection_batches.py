"""Batch rerun of the psfmachine injection test (probe.md, "Injection test in Kepler
Bonus batches"): injection_psfmachine, except each quarter's fit takes the host's TPF and the BATCH nearest long-cadence
TPFs on its channel, as Kepler Bonus batched them. Calibrators run first; batch TPFs go once a star is fitted.
Arguments: fetch|run|read PRF_DIR; run from the probe folder in the Python 3.11 venv probe.md names"""

import concurrent.futures
import json
import shutil
import sys
import time
from pathlib import Path

import astropy.units as u
import httpx
import lightkurve as lk
import numpy as np
import pandas as pd
import psfmachine.tpf  # ty: ignore[unresolved-import]  # only in the Python 3.11 venv
import pyia  # ty: ignore[unresolved-import]  # only in the Python 3.11 venv
from astropy.coordinates import SkyCoord
from astropy.io import fits
from psfmachine.machine import Machine  # ty: ignore[unresolved-import]  # only in the Python 3.11 venv
from scipy import sparse
from scipy.sparse.linalg import splu

from culprit_census.blending import injection_psfmachine as ip
from culprit_census.blending.injection_standin import TPFS, _draw

BATCH, SEARCH_AS, STARS_AT_ONCE, FETCH_GB = 199, 900, 1, 60  # a fit peaks near 6 GB; two at once hit memguard
CACHE, OUT = Path("data/tpf_batch"), Path("out/inject_batch")
MAST = "https://mast.stsci.edu/api/v0.1/Download/file"


def _solve(X, *, err: np.ndarray, flux: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = (X.T @ X.multiply(1 / err[:, None] ** 2)).tocsc() + sparse.diags(1 / sigma**2, format="csc")
    lu = splu(a)
    w = lu.solve(np.nan_to_num(X.T.dot(flux / err**2) + mu / sigma**2))
    return w, np.full(a.shape[0], np.nan)  # werrs feed only the unread light curves' flux_err; the inverse cost hours


# psfmachine 1.1.4's Machine.fit_model with its dense solve replaced by a sparse LU of the same system, and no inverse;
# its weights match to about 1e-11 relative (probe.md, batch deviation); a 200-TPF quarter fits in minutes, not hours
def _fit_model(self, fit_va: bool = False) -> None:
    mu = self.source_flux_estimates
    sigma = np.ones(self.mean_model.shape[0]) * 5 * np.abs(self.source_flux_estimates) ** 0.5
    self.model_flux = np.zeros(self.flux.shape) * np.nan
    self.ws, self.werrs = np.zeros((self.nt, self.mean_model.shape[0])), np.zeros((self.nt, self.mean_model.shape[0]))
    if fit_va:
        self.ws_va, self.werrs_va = np.zeros_like(self.ws), np.zeros_like(self.ws)
    for t in range(self.nt):
        X = self.mean_model.copy().T
        self.ws[t], self.werrs[t] = _solve(X, err=self.flux_err[t], flux=self.flux[t], mu=mu, sigma=sigma)
        self.model_flux[t] = X.dot(self.ws[t])
        if fit_va:
            X = self.perturbed_model(t).T
            self.ws_va[t], self.werrs_va[t] = _solve(X, err=self.flux_err[t], flux=self.flux[t], mu=mu, sigma=sigma)
            self.model_flux[t] = X.dot(self.ws_va[t])
    nodata = np.asarray(self.mean_model.sum(axis=1))[:, 0] == 0
    for a in [self.ws, self.werrs] + ([self.ws_va, self.werrs_va] if fit_va else []):
        a[:, nodata] *= np.nan


Machine.fit_model = _fit_model

BIG_DEG, TILE_DEG = 0.2, 0.15  # Gaia 500s on a 0.59-degree circle; bigger ones go as tiles (probe.md, Gaia deviation)
_gaia_one = psfmachine.tpf.get_gaia_sources


def _tiled(ra: float, dec: float, rad: float, magnitude_limit: int, epoch: float, dr: int) -> pd.DataFrame:
    step, frames = TILE_DEG * 1.3, []
    for y in np.arange(-rad, rad + step, step):
        for x in np.arange(-rad, rad + step, step):
            if np.hypot(x, y) > rad + TILE_DEG:
                continue
            tra, tdec = ra + x / np.cos(np.radians(dec + y)), dec + y
            frames.append(_query(f"1=CONTAINS(POINT('ICRS',{tra},{tdec}), CIRCLE('ICRS',ra,dec,{TILE_DEG})) AND "
                                 f"1=CONTAINS(POINT('ICRS',{ra},{dec}), CIRCLE('ICRS',ra,dec,{rad}))",
                                 magnitude_limit=magnitude_limit, epoch=epoch, dr=dr))  # fmt: skip
    return pd.concat(frames)


def _query(where: str, *, magnitude_limit: int, epoch: float, dr: int) -> pd.DataFrame:
    cols = "designation, coord1(prop) AS ra, coord2(prop) AS dec, parallax, parallax_error, pmra, pmdec, "
    cols += (
        "phot_g_mean_flux, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, phot_bp_mean_flux, phot_rp_mean_flux"
    )
    prop = f"EPOCH_PROP_POS(ra, dec, parallax, pmra, pmdec, 0, ref_epoch, {epoch}) AS prop"
    return pyia.GaiaData.from_query(
        f"SELECT {cols} FROM (SELECT *, {prop} FROM gaiadr{dr}.gaia_source WHERE {where}) AS subquery "
        f"WHERE phot_g_mean_mag<={magnitude_limit}"
    ).data.to_pandas()


def _gaia(ras: tuple, decs: tuple, rads: tuple, magnitude_limit: int = 18, epoch: float = 2020, dr: int = 3):
    big = {(a, b, r) for a, b, r in zip(ras, decs, rads, strict=False) if r > BIG_DEG}
    small = [(a, b, r) for a, b, r in zip(ras, decs, rads, strict=False) if r <= BIG_DEG]
    if not big:
        return _gaia_one(ras, decs, rads, magnitude_limit=magnitude_limit, epoch=epoch, dr=dr)
    frames = (
        [_gaia_one(*map(tuple, zip(*small, strict=False)), magnitude_limit=magnitude_limit, epoch=epoch, dr=dr)]
        if small
        else []
    )
    frames += [_tiled(*c, magnitude_limit, epoch, dr) for c in sorted(big)]
    return pd.concat(frames).drop_duplicates("designation").reset_index(drop=True)


psfmachine.tpf.get_gaia_sources = _gaia


def _get(client: httpx.Client, *, uri: str, d: Path) -> Path:
    f = d / uri.split("/")[-1]
    if not f.exists():
        tmp = f.with_suffix(".part")
        tmp.write_bytes(client.get(MAST, params={"uri": uri}).raise_for_status().content)
        tmp.rename(f)
    return f


def _batch(host: Path, *, d: Path) -> list[str]:
    h = fits.getheader(host)
    found = lk.search_targetpixelfile(
        f"{h['RA_OBJ']} {h['DEC_OBJ']}", radius=SEARCH_AS, mission="Kepler", cadence="long", quarter=h["QUARTER"]
    ).table
    sep = SkyCoord(h["RA_OBJ"] * u.deg, h["DEC_OBJ"] * u.deg).separation(
        SkyCoord(np.asarray(found["s_ra"]) * u.deg, np.asarray(found["s_dec"]) * u.deg)
    )
    uris = [str(found["dataURI"][i]) for i in np.argsort(sep.arcsec)]
    uris = [x for x in uris if x.split("/")[-1] != host.name]
    keep: list[str] = []
    with httpx.Client(timeout=120, follow_redirects=True) as c, concurrent.futures.ThreadPoolExecutor(8) as ex:
        for i in range(0, len(uris), 40):
            for f in ex.map(lambda x: _get(c, uri=x, d=d), uris[i : i + 40]):
                if fits.getheader(f)["CHANNEL"] == h["CHANNEL"] and len(keep) < BATCH:
                    keep.append(f.name)
                else:
                    f.unlink()
            if len(keep) >= BATCH:
                break
    return keep


def _order() -> list[dict]:
    path = OUT / "results.jsonl"
    done = {json.loads(x)["koi"] for x in path.read_text().splitlines()} if path.exists() else set()
    ctrl, cal = _draw()
    return [r for r in cal + ctrl if r["kepoi_name"] not in done]


def _quarters(r: dict) -> list[Path]:
    return [p for p in sorted((TPFS / f"{int(r['kepid']):09d}").glob("*.fits.gz")) if ip._has_shape(p)]


def fetch() -> None:
    """Download the batches of the unfitted stars in run order, until BUDGET_S or FETCH_GB on disk; rerun to resume."""
    start = time.time()
    for r in _order():
        d = CACHE / r["kepid"]
        d.mkdir(parents=True, exist_ok=True)
        for p in _quarters(r):
            used = sum(f.stat().st_size for f in CACHE.rglob("*.fits.gz")) / 1e9
            if time.time() - start > ip.BUDGET_S or used > FETCH_GB:
                print(f"stopped at {r['kepoi_name']}; {used:.1f} GB cached", flush=True)
                return
            lst = d / f"{p.name}.list"
            if not lst.exists():
                lst.write_text("\n".join(_batch(p, d=d)))
        print(r["kepoi_name"], "fetched", flush=True)


def _star(r: dict) -> list[dict]:
    d = CACHE / r["kepid"]
    ip.NB = d
    rows = ip._star(r)
    shutil.rmtree(d)
    return [x | {"batch": BATCH} for x in rows]


def run() -> None:
    """Fit, inject and classify one round of STARS_AT_ONCE fetched stars, in run order; rerun for the next round."""
    OUT.mkdir(parents=True, exist_ok=True)
    ready = [r for r in _order() if all((CACHE / r["kepid"] / f"{p.name}.list").exists() for p in _quarters(r))][
        :STARS_AT_ONCE
    ]
    with concurrent.futures.ProcessPoolExecutor(STARS_AT_ONCE) as pool, open(OUT / "results.jsonl", "a") as fh:
        for rows in pool.map(_star, ready):
            fh.write("".join(json.dumps(x) + "\n" for x in rows))
            fh.flush()
            print(rows[0]["koi"], [(x["kind"], x["cls"]) for x in rows], flush=True)


if __name__ == "__main__":
    ip.OUT = OUT
    {"fetch": fetch, "run": run, "read": ip.read}[sys.argv[1]]()
