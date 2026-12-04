"""Which public archives hold an exposure of 6733428488637673984 inside ASAS-SN's gap around the 2017-03 fade, frozen in
probe.md on 2026-11-14 before any archive is queried at the star: SkyMapper DR4 detections, ESO raw frames, NOIRLab
Astro Data Archive files and Gaia DR3's epoch-photometry flag. Lists exposures only; no brightness is read.
Usage: archive_exposures.py RA DEC GAIA_ID"""

import math
import sys
from datetime import datetime, timedelta

import httpx

from neowise_collisions.archives_2017.atlas_forced_photometry import GAP

SKYMAPPER = "https://api.skymapper.nci.org.au/public/tap/sync"
ESO = "https://archive.eso.org/tap_obs/sync"
NOIRLAB = "https://astroarchive.noirlab.edu/api/adv_search/find/?rectype=file&limit=5000"
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
MATCH_AS = 3.0  # SkyMapper detection within 3 arcsec of the Gaia position
NEAR_DEG = 1.1  # DECam's field radius, the widest NOIRLab camera; frames centred farther cannot hold the star
PAD_D = 2.0  # exposures listed within 2 days of the gap, so a near miss is seen


def _mjd(v: str) -> float:
    try:
        return float(v)
    except ValueError:
        return (
            datetime.fromisoformat(v.replace("Z", "")).replace(tzinfo=None) - datetime(1858, 11, 17)
        ).total_seconds() / 86400


def _iso(mjd: float) -> str:
    return (datetime(1858, 11, 17) + timedelta(days=mjd)).isoformat(timespec="seconds")


def _sep_deg(ra1: float, *, de1: float, ra2: float, de2: float) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, de1, ra2, de2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(min(1.0, c)))


def _tap(c: httpx.Client, *, url: str, q: str) -> list[dict]:
    r = c.post(url, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q})
    r.raise_for_status()
    lines = r.text.strip().splitlines()
    head = lines[0].split(",")
    return [dict(zip(head, ln.split(","), strict=False)) for ln in lines[1:]]


def main() -> None:
    """Print every exposure near the gap by archive, marking those inside it, and the call."""
    ra, dec, gid = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    lo, hi = GAP[0] - PAD_D, GAP[1] + PAD_D
    hits: list[str] = []
    with httpx.Client(timeout=300) as c:
        q = (
            "SELECT p.image_id, p.filter, i.date FROM dr4.photometry p JOIN dr4.images i ON p.image_id = i.image_id "
            f"WHERE 1 = CONTAINS(POINT('ICRS', p.ra_img, p.decl_img), CIRCLE('ICRS', {ra}, {dec}, {MATCH_AS / 3600}))"
        )
        rows = _tap(c, url=SKYMAPPER, q=q)
        print(f"SkyMapper DR4: {len(rows)} detections at the star")
        for r in rows:
            t = _mjd(r["date"])
            if lo <= t <= hi:
                inside = GAP[0] < t < GAP[1]
                print(f"  image {r['image_id']} {r['filter']} MJD {t:.4f}{' in gap' if inside else ''}")
                hits += [f"SkyMapper {r['image_id']}"] * inside
        q = (
            "SELECT dp_id, instrument, filter_path, mjd_obs, exposure, ra, dec FROM dbo.raw "
            f"WHERE mjd_obs BETWEEN {lo} AND {hi} AND dp_cat = 'SCIENCE' "
            f"AND dec BETWEEN {dec - NEAR_DEG} AND {dec + NEAR_DEG} "
            f"AND ra BETWEEN {ra - 2 * NEAR_DEG} AND {ra + 2 * NEAR_DEG}"
        )  # a box, not CONTAINS: ESO's geography routine fails on frames with invalid coordinates
        rows = [
            r
            for r in _tap(c, url=ESO, q=q)
            if _sep_deg(ra, de1=dec, ra2=float(r["ra"]), de2=float(r["dec"])) <= NEAR_DEG
        ]
        print(f"ESO raw science frames centred within {NEAR_DEG} deg, MJD {lo:.1f}-{hi:.1f}: {len(rows)}")
        for r in rows:
            t = float(r["mjd_obs"])
            inside = GAP[0] < t < GAP[1]
            print(f"  {r['dp_id']} {r['instrument']} {r['filter_path']} MJD {t:.4f} {r['exposure']} s "
                  f"at {float(r['ra']):.3f} {float(r['dec']):.3f}{' in gap' if inside else ''}")  # fmt: skip
            hits += [f"ESO {r['dp_id']}"] * inside
        body = {
            "outfields": [
                "archive_filename",
                "instrument",
                "ifilter",
                "dateobs_center",
                "exposure",
                "ra_center",
                "dec_center",
            ],
            "search": [
                ["dateobs_center", _iso(lo), _iso(hi)],  # mjd_obs is an AUX field it will not search alone
                ["ra_center", ra - 3, ra + 3],
                ["dec_center", dec - NEAR_DEG, dec + NEAR_DEG],
            ],
        }
        r = c.post(NOIRLAB, json=body)
        r.raise_for_status()
        rows = [
            x
            for x in r.json()[1:]
            if x.get("ra_center") is not None
            and _sep_deg(ra, de1=dec, ra2=x["ra_center"], de2=x["dec_center"]) <= NEAR_DEG
        ]
        print(f"NOIRLab files centred near the star, MJD {lo:.1f}-{hi:.1f}: {len(rows)}")
        for x in rows:
            t = _mjd(x["dateobs_center"])
            inside = GAP[0] < t < GAP[1]
            print(f"  {x['archive_filename']} {x['instrument']} {x['ifilter']} MJD {t:.4f} {x['exposure']} s "
                  f"at {x['ra_center']:.3f} {x['dec_center']:.3f}{' in gap' if inside else ''}")  # fmt: skip
            hits += [f"NOIRLab {x['archive_filename']}"] * inside
        rows = _tap(c, url=GAIA, q=f"SELECT has_epoch_photometry FROM gaiadr3.gaia_source WHERE source_id = {gid}")
        print(f"Gaia DR3 epoch photometry: {rows[0]['has_epoch_photometry'] if rows else 'source not found'}")
    print(f"Call: {'covered' if hits else 'uncovered'} (decides); {len(hits)} exposure(s) in the gap")


if __name__ == "__main__":
    main()
