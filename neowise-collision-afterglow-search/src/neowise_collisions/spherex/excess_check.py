"""The SPHEREx check fixed in probe.md on 2026-11-14 before its data is read: is a star's 4.2-5.0 um light, relative to
matched field stars measured the same way in the same images, above its 0.75-2.0 um level, as a warm excess makes it?
Usage: excess_check.py OUT_TSV SOURCE_ID   (writes per-image photometry, prints the binned ratio and the call)"""

import csv
import io
import statistics as st
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

from neowise_collisions.vetting.light_curve_review import _query
from neowise_collisions.vetting.single_candidate_vetting import _irsa

IBE = "https://irsa.ipac.caltech.edu/"
CUT_DEG, COMP_AM = 0.22, 6.0  # cutout side; comparison radius in arcmin
COLOUR_TOL, G_RANGE, RUWE_MAX, ISO_AS, ISO_DG, MAX_COMP = 0.2, (10.5, 15.0), 1.4, 12.0, 2.5, 20
CORE, RING, EDGE = 2, 4, 5  # 5x5 aperture, 9x9 ring, pixels kept from the cutout edge
BAD = sum(1 << b for b in (0, 1, 2, 6, 7, 9, 10, 11, 15, 17, 19, 20, 22, 23, 24, 25, 26, 27, 28))  # not 12, 14, 21
MIN_COMP = 3
NORM, BAND_A, BAND_B = (0.75, 2.0), (3.2, 3.6), (4.2, 5.0)  # micron
EXCESS, SIG = 0.10, 5.0
BINS = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)


def _stars(sid: str) -> list[dict]:
    t = _query(f"SELECT ra, dec, phot_g_mean_mag, bp_rp FROM gaiadr3.gaia_source WHERE source_id = {sid}")[0]
    ra, dec, br = float(t["ra"]), float(t["dec"]), float(t["bp_rp"])
    cone = f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {COMP_AM / 60 + ISO_AS / 3600}))=1"
    rows = _query(f"SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, ruwe FROM gaiadr3.gaia_source WHERE {cone}")
    c = np.cos(np.radians(dec))
    for r in rows:
        r["x"], r["y"] = (float(r["ra"]) - ra) * c * 3600, (float(r["dec"]) - dec) * 3600
    out = [{"sid": sid, "ra": ra, "dec": dec}]
    for r in sorted(rows, key=lambda r: np.hypot(r["x"], r["y"])):
        if r["source_id"] == sid or not r["bp_rp"] or not r["ruwe"] or np.hypot(r["x"], r["y"]) > COMP_AM * 60:
            continue
        g = float(r["phot_g_mean_mag"])
        if not (G_RANGE[0] <= g <= G_RANGE[1] and abs(float(r["bp_rp"]) - br) <= COLOUR_TOL
                and float(r["ruwe"]) < RUWE_MAX):  # fmt: skip
            continue
        if any(np.hypot(o["x"] - r["x"], o["y"] - r["y"]) < ISO_AS and float(o["phot_g_mean_mag"] or 99) < g + ISO_DG
               and o is not r for o in rows):  # fmt: skip
            continue
        out.append({"sid": r["source_id"], "ra": float(r["ra"]), "dec": float(r["dec"])})
        if len(out) > MAX_COMP:
            break
    return out


def _uris(client: httpx.Client, *, ra: float, dec: float) -> list[str]:
    dids = [r["obs_publisher_did"] for r in _irsa(client, q="SELECT obs_publisher_did FROM spherex.obscore WHERE "
                                                  f"CONTAINS(POINT('ICRS', {ra}, {dec}), s_region)=1")]  # fmt: skip
    uris: set[str] = set()
    for i in range(0, len(dids), 50):
        ids = ", ".join(f"'{d}'" for d in dids[i : i + 50])
        q = ("SELECT a.uri FROM spherex.plane p JOIN spherex.artifact a ON a.planeid = p.planeid "
             f"WHERE a.producttype = 'science' AND p.obs_publisher_did IN ({ids})")  # fmt: skip
        uris.update(r["uri"] for r in _irsa(client, q=q))
    return sorted(uris)


def _measure(uri: str, *, stars: list[dict]) -> list[dict]:
    url = f"{IBE}{uri}?center={stars[0]['ra']},{stars[0]['dec']}&size={CUT_DEG}"
    for i in range(8):
        r = httpx.get(url, timeout=300)
        if r.status_code == 200 and r.content[:6] == b"SIMPLE":
            break
        time.sleep(2**i)  # IBE answers 503 "Server busy" under load
    else:
        raise RuntimeError(f"cutout failed: {uri} {r.status_code} {r.text[:80]}")
    with fits.open(io.BytesIO(r.content)) as h, warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        img, flg, hd = h["IMAGE"].data.astype(float), h["FLAGS"].data, h["IMAGE"].header
        sky, wav = WCS(hd), WCS(hd, fobj=h, key="W")
        mjd = float(hd["MJD-AVG"])
    out = []
    for s in stars:
        x, y = (int(round(float(v))) for v in sky.world_to_pixel_values(s["ra"], s["dec"]))
        if not (EDGE <= x < img.shape[1] - EDGE and EDGE <= y < img.shape[0] - EDGE):
            continue
        if np.any(flg[y - 1 : y + 2, x - 1 : x + 2] & BAD):
            continue
        box = img[y - RING : y + RING + 1, x - RING : x + RING + 1].copy()
        core = img[y - CORE : y + CORE + 1, x - CORE : x + CORE + 1]
        box[RING - CORE : RING + CORE + 1, RING - CORE : RING + CORE + 1] = np.nan
        flux = float(np.nansum(core) - core.size * np.nanmedian(box))
        lam = float(wav.pixel_to_world_values(x, y)[0])
        out.append({"uri": uri, "mjd": mjd, "sid": s["sid"], "lam": lam, "flux": flux})
    return out


def _ratio(rows: list[dict], *, target: str) -> list[tuple[float, float]]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["uri"], []).append(r)
    out = []
    for rs in by.values():
        t = [r for r in rs if r["sid"] == target]
        comp = [r["flux"] for r in rs if r["sid"] != target and r["flux"] > 0]
        if t and len(comp) >= MIN_COMP:
            out.append((t[0]["lam"], t[0]["flux"] / st.median(comp)))
    return out


def _excess(pts: list[tuple[float, float]], *, band: tuple[float, float]) -> tuple[float, float, int]:
    norm = st.median(r for lam, r in pts if NORM[0] <= lam < NORM[1])
    b = [r / norm for lam, r in pts if band[0] <= lam < band[1]]
    if len(b) < 3:
        return float("nan"), float("nan"), len(b)
    return st.median(b) - 1, 1.4826 * st.median(abs(v - st.median(b)) for v in b) / len(b) ** 0.5, len(b)


def main() -> None:
    """Measure the star and its comparisons in every SPHEREx image and print the call."""
    out, sid = Path(sys.argv[1]), sys.argv[2]
    stars = _stars(sid)
    with httpx.Client(timeout=600) as client:
        uris = _uris(client, ra=stars[0]["ra"], dec=stars[0]["dec"])
    print(f"{sid}: {len(stars) - 1} comparison stars, {len(uris)} SPHEREx images")
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for rs in pool.map(lambda u: _measure(u, stars=stars), uris) for r in rs]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uri", "mjd", "sid", "lam", "flux"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    pts = _ratio(rows, target=sid)
    norm = st.median(r for lam, r in pts if NORM[0] <= lam < NORM[1])
    print(f"Images with the target and {MIN_COMP}+ comparisons: {len(pts)}; MJD {min(r['mjd'] for r in rows):.0f}-"
          f"{max(r['mjd'] for r in rows):.0f}")  # fmt: skip
    for lo, hi in zip(BINS, BINS[1:], strict=False):
        b = [r / norm for lam, r in pts if lo <= lam < hi]
        print(f"  {lo:.2f}-{hi:.2f} um: {len(b):3d} points, ratio {st.median(b) if b else float('nan'):.3f}")
    ea, sa, na = _excess(pts, band=BAND_A)
    eb, sb, nb = _excess(pts, band=BAND_B)
    print(f"Target excess {BAND_A[0]}-{BAND_A[1]} um: {ea:+.3f} ± {sa:.3f} ({na}); "
          f"{BAND_B[0]}-{BAND_B[1]} um: {eb:+.3f} ± {sb:.3f} ({nb})")  # fmt: skip
    null = []
    for c in stars[1:]:
        ec, sc, nc = _excess(_ratio([r for r in rows if r["sid"] != sid], target=c["sid"]), band=BAND_B)
        null.append(ec)
        print(f"  comparison {c['sid']}: {BAND_B[0]}-{BAND_B[1]} um {ec:+.3f} ± {sc:.3f} ({nc})")
    top = max((e for e in null if e == e), default=float("nan"))
    call = ("excess" if eb >= EXCESS and eb >= SIG * sb and eb > top else "none" if eb + 3 * sb < EXCESS
            else "undecided")  # fmt: skip
    print(f"SPHEREx 4.2-5.0 um excess: {call} (largest comparison {top:+.3f})")


if __name__ == "__main__":
    main()
