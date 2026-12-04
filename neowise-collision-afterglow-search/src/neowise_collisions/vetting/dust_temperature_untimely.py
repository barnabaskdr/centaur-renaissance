"""The dust-temperature fit of dust_temperature.py rerun on unTimely's per-epoch coadd photometry, fixed in probe.md on
2026-11-14 before this data is read: same episode window, excess, spread and calls, deeper epochs in place of visits.
Usage: dust_temperature_untimely.py VET_DIR SOURCE_ID...   (episode windows from VET_DIR's flagged_irsa shards)"""

import csv
import io
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import astropy.units as u
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pfs
from astropy_healpix import HEALPix
from probe_common.containers import members

from neowise_collisions.vetting.dust_temperature import DRAWS, HOT, SEED, WARM, ZP_JY, _temp
from neowise_collisions.vetting.light_curve_review import _query, ok, visits
from neowise_collisions.vetting.optical_dimming import EDGE_D, _episode

PARQUET = "nasa-irsa-wise/unwise/neo7/catalogs/time_domain/healpix_k5/unwise-neo7-time_domain-healpix_k5.parquet"
MATCH_AS = 2.5  # arcsec from the proper-motion-corrected Gaia position
GAIA_EPOCH = 57388.5  # MJD of 2016.0


def _epochs(
    s3: pfs.S3FileSystem, *, ra: float, dec: float, pm: tuple[float, float]
) -> list[tuple[float, float, float]]:
    pix = int(HEALPix(nside=32, order="nested").lonlat_to_healpix(ra * u.deg, dec * u.deg))
    d = ds.dataset(f"{PARQUET}/healpix_k0={pix // 1024}/healpix_k5={pix}/", filesystem=s3, format="parquet")
    w, c = 0.002, np.cos(np.radians(dec))
    flt = ((pc.field("ra") > ra - w / c) & (pc.field("ra") < ra + w / c) & (pc.field("dec") > dec - w)
           & (pc.field("dec") < dec + w) & (pc.field("primary") == 1))  # fmt: skip
    t = d.to_table(columns=["ra", "dec", "flux", "band", "MJDMEAN"], filter=flt).to_pandas()
    best: dict[tuple[int, int], tuple[float, float, float]] = {}  # (epoch day, band) -> (sep, mjd, mag)
    for r in t.itertuples():
        yr = (r.MJDMEAN - GAIA_EPOCH) / 365.25
        x, y = ra + pm[0] * yr / 3.6e6 / c, dec + pm[1] * yr / 3.6e6
        sep = 3600 * float(np.hypot((r.ra - x) * c, r.dec - y))
        k = (round(r.MJDMEAN), int(r.band))
        if sep < MATCH_AS and r.flux > 0 and (k not in best or sep < best[k][0]):
            best[k] = (sep, float(r.MJDMEAN), 22.5 - 2.5 * float(np.log10(r.flux)))
    days = sorted({k[0] for k in best if (k[0], 1) in best and (k[0], 2) in best})
    return [(best[(k, 1)][1], best[(k, 1)][2], best[(k, 2)][2]) for k in days]


def _star(sid: str, *, rows: list[dict], s3: pfs.S3FileSystem, rng: np.random.Generator) -> None:
    lo, hi = _episode(visits(rows))
    g = _query(f"SELECT ra, dec, pmra, pmdec FROM gaiadr3.gaia_source WHERE source_id = {sid}")[0]
    E = _epochs(s3, ra=float(g["ra"]), dec=float(g["dec"]), pm=(float(g["pmra"] or 0), float(g["pmdec"] or 0)))
    inn = [e for e in E if lo - EDGE_D <= e[0] <= hi + EDGE_D]
    out = [e for e in E if e[0] < lo - 2 * EDGE_D or e[0] > hi + 2 * EDGE_D]
    for e in E:
        tag = "in " if e in inn else "out" if e in out else "edge"
        print(f"  MJD {e[0]:.0f} {tag}: W1 {e[1]:.3f} W2 {e[2]:.3f}")
    if len(inn) < 2 or len(out) < 2:
        print(f"{sid}: untested ({len(inn)} in, {len(out)} out)")
        return
    ex, draws = [], []
    for b in (0, 1):
        fi = [ZP_JY[b] * 10 ** (-0.4 * e[b + 1]) for e in inn]
        fo = [ZP_JY[b] * 10 ** (-0.4 * e[b + 1]) for e in out]
        sig = 1.4826 * float(st.median(abs(f - st.median(fo)) for f in fo)) * (1 / len(fi) + 1 / len(fo)) ** 0.5
        ex.append(float(st.median(fi) - st.median(fo)))
        draws.append(ex[-1] + sig * rng.standard_normal(DRAWS))
    t0 = float(_temp(np.array([ex[0] / ex[1]]))[0]) if ex[1] > 0 else float("nan")
    ts = _temp(np.where(draws[1] > 0, draws[0] / draws[1], -1.0))
    lo16, hi84 = np.nanpercentile(np.where(np.isnan(ts), 0.0, ts), [16, 84])
    call = ("hot" if lo16 > HOT else "cool" if hi84 < WARM[0] else "warm" if WARM[0] <= lo16 and hi84 <= WARM[1]
            else "unconstrained")  # fmt: skip
    print(f"{sid}: episode MJD {lo:.0f}-{hi:.0f}, {len(inn)} in / {len(out)} out epochs; excess W1 {1e3 * ex[0]:.2f} "
          f"mJy, W2 {1e3 * ex[1]:.2f} mJy; T {t0:.0f} K (16-84%: {lo16:.0f}-{hi84:.0f}); {call}")  # fmt: skip


def main() -> None:
    """Fit the frozen colour temperature on unTimely epochs for each named star."""
    vet, sids = Path(sys.argv[1]), sys.argv[2:]
    by: dict[str, list[dict]] = defaultdict(list)
    for _, blob in members(vet / "flagged_irsa", "flagged_*.csv"):
        for r in csv.DictReader(io.StringIO(blob.decode())):
            if r["sid"] in sids and ok(r):
                by[r["sid"]].append(r)
    s3 = pfs.S3FileSystem(anonymous=True, region="us-west-2")
    rng = np.random.default_rng(SEED)
    for sid in sids:
        _star(sid, rows=by[sid], s3=s3, rng=rng)
        print()


if __name__ == "__main__":
    main()
