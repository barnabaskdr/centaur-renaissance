"""Run the frozen T10 Ks-history test on VVVX tile-image cutouts (probe.md "Battery amendment 2").

VIRAC2 stops north of the star, so ESO's SODA service cuts each night's Ks tile image around it, measured in apertures
at Gaia DR4 positions; the star's after-minus-before Ks median is ranked among isolated field stars. Args: CACHE GAIA"""

import csv
import io
import math
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales

SID = 6733428488637673984
RA, DEC = 278.2758693, -36.1203545
TAP = "https://archive.eso.org/tap_obs/sync"
SODA = "https://dataportal.eso.org/dataPortal/soda/sync"
CUT_DEG = 0.045
BEFORE, AFTER = 57800, 58200
FIELD_DEG = 2 / 60
ISOLATION_ARCSEC = 2.0
APER_ARCSEC, SKY_IN, SKY_OUT = 1.0, 3.0, 5.0
MIN_NIGHTS = 3
MIN_FIELD = 20
DMAG = 1.0
EXCESS_PCT = 99.0
REF_MJD = 57936.375  # Gaia DR4 reference epoch J2017.5
WORKERS = 6


def _nights() -> pd.DataFrame:
    q = (
        "SELECT dp_id, t_min FROM ivoa.ObsCore WHERE obs_collection='VVVX' AND dataproduct_type='image' "
        "AND dataproduct_subtype IS NULL AND filter='Ks' "
        f"AND INTERSECTS(s_region, POINT('ICRS', {RA}, {DEC})) = 1"
    )
    r = httpx.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=600)
    r.raise_for_status()
    rows = pd.DataFrame(list(csv.DictReader(io.StringIO(r.text))))
    rows["t_min"] = rows.t_min.astype(float)
    rows["night"] = np.floor(rows.t_min).astype(int)
    return rows.sort_values("dp_id").groupby("night").head(1).sort_values("t_min").reset_index(drop=True)


def _cutout(cache: Path, *, dp_id: str) -> Path:
    out = cache / f"{dp_id}.fits"
    if not out.exists():
        params = {"ID": f"ivo://eso.org/ID?{dp_id}", "POS": f"CIRCLE {RA} {DEC} {CUT_DEG}"}
        r = httpx.get(SODA, params=params, timeout=600, follow_redirects=True)
        r.raise_for_status()
        out.with_suffix(".part").write_bytes(r.content)
        out.with_suffix(".part").replace(out)
    return out


def _gaia(gaia_dir: Path) -> pd.DataFrame:
    cols = ["source_id", "ra", "dec", "pmra", "pmdec", "phot_g_mean_mag"]
    g = pd.concat(pq.read_table(f, columns=cols).to_pandas() for f in sorted(gaia_dir.glob("GaiaSource_*.parquet")))
    cosd = math.cos(math.radians(DEC))
    g = g[(np.abs(g.dec - DEC) < CUT_DEG) & (np.abs((g.ra - RA) * cosd) < CUT_DEG)].reset_index(drop=True)
    x, y = g.ra.to_numpy() * cosd * 3600, g.dec.to_numpy() * 3600
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    np.fill_diagonal(d, np.inf)
    g["isolated"] = d.min(axis=1) > ISOLATION_ARCSEC
    g["sep"] = np.hypot((g.ra - RA) * cosd, g.dec - DEC)
    return g


def _photometry(path: Path, *, g: pd.DataFrame) -> tuple[float, np.ndarray]:
    with fits.open(path) as h:
        hdu = h[1] if len(h) > 1 else h[0]
        img, hdr = hdu.data.astype(float), hdu.header
    mjd = float(hdr["MJD-OBS"])
    yr = (mjd - REF_MJD) / 365.25
    ra = g.ra + np.nan_to_num(g.pmra) * yr / 3.6e6 / math.cos(math.radians(DEC))
    dec = g.dec + np.nan_to_num(g.pmdec) * yr / 3.6e6
    wcs = WCS(hdr)
    px, py = wcs.all_world2pix(ra, dec, 0)
    scale = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600)
    r_ap, r_in, r_out = APER_ARCSEC / scale, SKY_IN / scale, SKY_OUT / scale
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ks = np.full(len(g), np.nan)
    for i, (x, y) in enumerate(zip(px, py, strict=True)):
        if not (r_out <= x < nx - r_out and r_out <= y < ny - r_out):
            continue
        x0, x1, y0, y1 = int(x - r_out), int(x + r_out) + 2, int(y - r_out), int(y + r_out) + 2
        sub = img[y0:y1, x0:x1]
        rr = np.hypot(xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y)
        ap, sky = rr <= r_ap, (rr >= r_in) & (rr <= r_out)
        flux = float(np.nansum(sub[ap]) - np.nanmedian(sub[sky]) * ap.sum())
        if flux > 0:
            ks[i] = hdr["PHOTZP"] - 2.5 * math.log10(flux)
    return mjd, ks


def main() -> None:
    """Print the star's Ks change, its rank among isolated field stars and the call."""
    warnings.simplefilter("ignore", category=FITSFixedWarning)
    cache, gaia_dir = Path(sys.argv[1]), Path(sys.argv[2])
    cache.mkdir(parents=True, exist_ok=True)
    nights = _nights()
    print(
        f"T10 VVVX: {len(nights)} nights with a Ks tile image on the star "
        f"({int((nights.t_min < BEFORE).sum())} before MJD {BEFORE}, {int((nights.t_min > AFTER).sum())} after {AFTER})"
    )
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        paths = list(pool.map(lambda d: _cutout(cache=cache, dp_id=d), nights.dp_id))
    g = _gaia(gaia_dir)
    phot = [_photometry(path=p, g=g) for p in paths]
    mjd = np.array([m for m, _ in phot])
    ks = np.column_stack([k for _, k in phot])
    pre, post = ks[:, mjd < BEFORE], ks[:, mjd > AFTER]
    n_pre, n_post = np.isfinite(pre).sum(axis=1), np.isfinite(post).sum(axis=1)
    ok = (n_pre >= MIN_NIGHTS) & (n_post >= MIN_NIGHTS)
    with np.errstate(all="ignore"):
        pre_med = np.nanmedian(pre, axis=1)
        rise = pre_med - np.nanmedian(post, axis=1)  # positive: brighter after
    star = int(np.flatnonzero(g.source_id.to_numpy() == SID)[0])
    print(
        f"  star: {n_pre[star]} nights before, {n_post[star]} after; isolated {bool(g.isolated[star])}; "
        f"Ks before {pre_med[star]:.2f}"
    )
    if not ok[star]:
        print(f"  → under {MIN_NIGHTS} nights on a side; untestable")
        return
    ctrl = ok & g.isolated.to_numpy() & (g.sep.to_numpy() < FIELD_DEG) & (np.abs(pre_med - pre_med[star]) <= DMAG)
    ctrl[star] = False
    print(f"  {int(ctrl.sum())} controls within 2′, isolated, within {DMAG} mag")
    if ctrl.sum() < MIN_FIELD:
        print(f"  → under {MIN_FIELD} controls; untestable")
        return
    line = float(np.percentile(rise[ctrl], EXCESS_PCT))
    pct = float((rise[ctrl] < rise[star]).mean() * 100)
    call = "Ks EXCESS" if rise[star] > line else "no excess"
    print(
        f"  star brightened {rise[star]:+.3f} mag; controls' median {float(np.median(rise[ctrl])):+.3f}, "
        f"99th percentile {line:+.3f}; star at {pct:.1f}th → {call}"
    )


if __name__ == "__main__":
    main()
