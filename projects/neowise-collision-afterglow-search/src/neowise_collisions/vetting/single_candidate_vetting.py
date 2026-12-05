"""The single-candidate vetting fixed in probe.md on 2026-11-14 before its new data is read: ASAS-SN g by camera, a
field-star test of the 2018 step, Gaia and CatWISE neighbours, Gaia parameters and age, VizieR tables and TESS dips.
Usage: single_candidate_vetting.py VET_DIR SOURCE_ID   (reads VET_DIR's flagged_irsa shards; prints the log)"""

import csv
import io
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
from astropy.io import fits
from astroquery.mast import Observations
from probe_common.containers import members
from pyasassn.client import SkyPatrolClient

from neowise_collisions.vetting.light_curve_review import _query, ok, visits
from neowise_collisions.vetting.optical_dimming import ASASSN_BRIGHT, EDGE_D, REJECT, _call, _episode

VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"  # the CDS server answers 404 to ASU
CLASS_UCDS = ("src.class", "src.var", "meta.code.class")
IRSA = "https://irsa.ipac.caltech.edu/TAP/sync"
FIELD_AM, RISE, NEAR_W2, RISE_FRAC, MIN_FIELD = 6.0, 0.3, 1.0, 0.10, 10  # arcmin, mag, mag, fraction, stars
NEIGH_AS, BLEND_AS, BLEND_DG = 12.0, 6.0, 4.0  # arcsec, arcsec, mag
YOUNG_GYR, VIZIER_AS = 0.2, 5.0
DIP, BIN_D = 0.01, 0.25  # TESS: fractional depth, bin width in days
LC_PROJECTS = ("SPOC", "TESS-SPOC", "QLP")  # pipelines with a detrended flux column
PRE, POST = (56658, 58119), (58119, 58849)  # MJD 2014-01-01..2018-01-01 and 2018-01-01..2020-01-01


def _irsa(client: httpx.Client, *, q: str) -> list[dict]:
    r = client.get(IRSA, params={"QUERY": q, "FORMAT": "csv"})
    r.raise_for_status()
    if r.text.startswith("<?xml"):
        raise RuntimeError(f"IRSA TAP error: {r.text[:400]}")
    return list(csv.DictReader(io.StringIO(r.text)))


def _asassn_cameras(sp: SkyPatrolClient, *, ra: float, dec: float, lo: float, hi: float) -> None:
    cat = sp.cone_search(ra_deg=ra, dec_deg=dec, radius=3.0, units="arcsec", catalog="master_list")
    if cat is None or len(cat) == 0:
        print('ASAS-SN g by camera: uncovered (no ASAS-SN source within 3")')
        return
    lc = sp.query_list([int(cat.iloc[0]["asas_sn_id"])], catalog="master_list", id_col="asas_sn_id", download=True,
                       threads=1)  # fmt: skip
    cams: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for x in lc.data.itertuples():
        if x.quality == "G" and x.mag_err < 0.1 and x.phot_filter == "g":
            cams[x.camera].append((x.jd - 2400000.5, x.mag))
    calls = []
    for cam, pts in sorted(cams.items()):
        if st.median(m for _, m in pts) < ASASSN_BRIGHT:
            continue
        c, d, n_in, n_out = _call(pts, lo=lo, hi=hi)
        if c != "uncovered":
            calls.append(c)
        seasons: dict[int, list[float]] = defaultdict(list)
        for t, m in pts:
            seasons[int((t - 51360) // 365.25) + 1999].append(m)  # season Y runs July Y to June Y+1
        prof = ", ".join(f"{y}/{(y + 1) % 100:02d} {st.median(v):.3f} ({len(v)})" for y, v in sorted(seasons.items()))
        print(f"  camera {cam}: {c} {'' if d is None else f'{d:+.3f}'} ({n_in}/{n_out}); seasons {prof}")
    call = ("brightens" if "brightens" in calls else "holds" if "dims" in calls
            else "no camera dims" if calls else "uncovered")  # fmt: skip
    print(f"ASAS-SN g by camera: {call}")


def _field_step(client: httpx.Client, *, ra: float, dec: float, target_w2: float) -> None:
    cone = f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {FIELD_AM / 60}))=1"
    cols = "allwise_cntr, ra, dec, mjd, w1mpro, w2mpro, qual_frame, cc_flags, nb, qi_fact, saa_sep, moon_masked"
    rows = _irsa(client, q=f"SELECT {cols} FROM neowiser_p1bs_psd WHERE {cone} AND r_allwise < 3")
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["allwise_cntr"] and ok(r):
            by[r["allwise_cntr"]].append(r)
    near_ra = np.cos(np.radians(dec))
    tested = rose = 0
    for rs in by.values():
        if min(((float(r["ra"]) - ra) * near_ra) ** 2 + (float(r["dec"]) - dec) ** 2 for r in rs) < (3 / 3600) ** 2:
            continue  # the target itself
        V = visits(rs)
        pre = [v[2] for v in V if PRE[0] <= v[0] < PRE[1]]
        post = [v[2] for v in V if POST[0] <= v[0] < POST[1]]
        if len(pre) < 3 or len(post) < 2 or abs(st.median(pre) - target_w2) > NEAR_W2:
            continue
        tested += 1
        rose += st.median(pre) - st.median(post) >= RISE
    verdict = ("untested" if tested < MIN_FIELD else "instrumental" if rose / tested >= RISE_FRAC
               else "not instrumental")  # fmt: skip
    print(f"Field stars within {FIELD_AM}': {len(by)} sources, {tested} near the target's W2, {rose} rose; {verdict}")


def _neighbours(client: httpx.Client, *, ra: float, dec: float, g: float) -> None:
    near = f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec}))"
    cone = f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {NEIGH_AS / 3600}))=1"
    gaia = _query(f"SELECT source_id, phot_g_mean_mag, bp_rp, {near} * 3600 AS sep FROM gaiadr3.gaia_source "
                  f"WHERE {cone} ORDER BY sep")  # fmt: skip
    cw = _irsa(client, q=f"SELECT source_name, ra, dec, w1mpro, w2mpro FROM catwise_2020 WHERE {cone}")
    for r in cw:
        r["sep"] = 3600 * np.hypot((float(r["ra"]) - ra) * np.cos(np.radians(dec)), float(r["dec"]) - dec)
    cw.sort(key=lambda r: r["sep"])
    risk = []
    for r in gaia:
        print(f'  Gaia {r["source_id"]}: G {r["phot_g_mean_mag"]} BP-RP {r["bp_rp"]} at {float(r["sep"]):.1f}"')
        if 0.3 < float(r["sep"]) < BLEND_AS and float(r["phot_g_mean_mag"]) - g <= BLEND_DG:
            risk.append(f"Gaia {r['source_id']}")
    for i, r in enumerate(cw):
        print(f'  CatWISE {r["source_name"]}: W1 {r["w1mpro"]} W2 {r["w2mpro"]} at {float(r["sep"]):.1f}"')
        if i > 0 and float(r["sep"]) < BLEND_AS:
            risk.append(f"CatWISE {r['source_name']}")
    print(f"Blend risk: {', '.join(risk) or 'none'}")


def _gaia(sid: str) -> tuple[float, float, float]:
    g = _query("SELECT ra, dec, phot_g_mean_mag, bp_rp, parallax, parallax_error, ruwe, phot_variable_flag, "
               f"non_single_star FROM gaiadr3.gaia_source WHERE source_id = {sid}")[0]  # fmt: skip
    cols = "teff_gspphot, logg_gspphot, mh_gspphot, age_flame, mass_flame, classprob_dsc_combmod_star"
    ap = _query(f"SELECT {cols} FROM gaiadr3.astrophysical_parameters WHERE source_id = {sid}")
    print(f"Gaia: {g}")
    print(f"Gaia AP: {ap[0] if ap else 'none'}")
    age = ap[0]["age_flame"] if ap else ""
    print(f"FLAME age: {age or 'none'} Gyr; young by age: {bool(age) and float(age) < YOUNG_GYR}")
    return float(g["ra"]), float(g["dec"]), float(g["phot_g_mean_mag"])


def _vizier(client: httpx.Client, ra: float, dec: float) -> None:
    r = client.get(VIZIER, params={"-c": f"{ra} {dec:+}", "-c.rs": VIZIER_AS, "-out.max": 5})
    r.raise_for_status()
    title, tables = "", []  # (catalogue title, table name, class-like column indexes, rows)
    for line in r.text.splitlines():
        if line.startswith("#RESOURCE"):
            title = ""
        elif line.startswith("#Title: ") and not title:
            title = line[8:]
        elif line.startswith("#Table"):
            tables.append([title, "", [], []])
        elif tables and line.startswith("#Name: ") and not tables[-1][1]:
            tables[-1][1] = line[7:]
        elif tables and line.startswith("#Column"):
            if any(k in line for k in CLASS_UCDS):
                tables[-1][2].append(line.split("\t")[1])
        elif tables and line and not line.startswith(("#", "-")):
            tables[-1][3].append(line.split("\t"))
    print(f'VizieR tables with a row within {VIZIER_AS}": {sum(1 for t in tables if len(t[3]) > 2)}')
    for title, name, cls, rows in tables:
        if len(rows) <= 2:  # header and units lines only
            continue
        head = rows[0]
        shown = {c: [x[head.index(c)] for x in rows[2:] if head.index(c) < len(x)] for c in cls if c in head}
        print(f"  {name} ({title[:80]}): {len(rows) - 2} rows{f'; {shown}' if shown else ''}")
    print(f"Optical-check reject classes to look for: {', '.join(REJECT)}")


def _tess(ra: float, *, dec: float, lo: float, hi: float, work: Path) -> None:
    obs = Observations.query_criteria(coordinates=f"{ra} {dec}", radius=0.001, obs_collection=["TESS", "HLSP"],
                                      dataproduct_type="timeseries")  # fmt: skip
    prods = Observations.get_product_list(obs)
    lcs = prods[[str(f).endswith(("lc.fits", "llc.fits")) and str(p) in LC_PROJECTS
                 for f, p in zip(prods["productFilename"], prods["project"], strict=False)]]  # fmt: skip
    print(f"TESS light-curve files: {len(lcs)} ({sorted(set(str(p) for p in lcs['project']))})")
    if len(lcs) == 0:
        return
    paths = Observations.download_products(lcs, download_dir=str(work))["Local Path"]
    for p in sorted(paths):
        with fits.open(p) as h:
            d, hdr = h[1].data, h[0].header
            col = next((c for c in ("PDCSAP_FLUX", "KSPSAP_FLUX", "DET_FLUX") if c in d.columns.names), "")
            if not col:
                print(f"  {Path(p).name}: no detrended flux column")
                continue
            t, f = np.asarray(d["TIME"], float), np.asarray(d[col], float)
            q = np.asarray(d["QUALITY"]) == 0 if "QUALITY" in d.columns.names else np.ones(len(t), bool)
        good = np.isfinite(t) & np.isfinite(f) & q
        t, f = t[good], f[good] / np.median(f[good])
        mjd = t + 57000 - 0.5  # BTJD = BJD - 2457000
        edges = np.arange(t.min(), t.max() + BIN_D, BIN_D)
        idx = np.digitize(t, edges)
        b = np.array([np.median(f[idx == i]) for i in np.unique(idx) if (idx == i).sum() >= 5])
        low = b < 1 - DIP
        dips = sum(1 for i in range(len(b) - 1) if low[i] and low[i + 1] and (i == 0 or not low[i - 1]))
        where = "in episode" if lo - EDGE_D <= np.median(mjd) <= hi + EDGE_D else "outside"
        print(f"  sector {hdr.get('SECTOR')} {hdr.get('ORIGIN', '')} {col}: MJD {mjd.min():.0f}-{mjd.max():.0f} "
              f"({where}); {len(b)} bins, scatter {np.std(b):.4f}, min {b.min():.4f}, dips {dips}")  # fmt: skip


def main() -> None:
    """Run every frozen check on one survivor and print the call's inputs."""
    vet, sid = Path(sys.argv[1]), sys.argv[2]
    raw = [r for _, blob in members(vet / "flagged_irsa", "flagged_*.csv")
           for r in csv.DictReader(io.StringIO(blob.decode())) if r["sid"] == sid and ok(r)]  # fmt: skip
    V = visits(raw)
    lo, hi = _episode(V)
    base = sorted(V, key=lambda v: -v[2])[: max(3, len(V) // 2)]
    w2 = float(st.median(v[2] for v in base))
    print(f"{sid}: episode MJD {lo:.0f}-{hi:.0f}, baseline W2 {w2:.3f}")
    ra, dec, g = _gaia(sid)
    with httpx.Client(timeout=300) as client:
        _asassn_cameras(SkyPatrolClient(), ra=ra, dec=dec, lo=lo, hi=hi)
        _field_step(client, ra=ra, dec=dec, target_w2=w2)
        _neighbours(client, ra=ra, dec=dec, g=g)
        _vizier(client, ra, dec)
    _tess(ra, dec=dec, lo=lo, hi=hi, work=vet / f"tess_{sid}")


if __name__ == "__main__":
    main()
