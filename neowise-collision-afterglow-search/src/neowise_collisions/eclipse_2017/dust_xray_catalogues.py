"""Catalogue checks on what eclipsed 6733428488637673984 in 2017: dust before the event and X-rays (exploratory).

AllWISE (2010) at 12 and 22 um against the dust fitted after the event, and eRASS1 within 30 arcsec with its
coverage. Usage: dust_xray_catalogues.py"""

import io
import math

import httpx
from astropy.io.votable import parse_single_table

from neowise_collisions.eclipse_2017.occulter_geometry import F_W2_MJY, T_DUST

RA, DEC = 278.275864, -36.120291
W3_ZP_JY, W4_ZP_JY = 31.674, 8.363  # WISE Vega zero points (Wright et al. 2010)
W1_W3_PHOT = 0.03  # W1-W3 of a 6,000 K dwarf's photosphere


def _tap(url: str, *, query: str) -> list[dict]:
    r = httpx.post(f"{url}/sync", data={"QUERY": query, "LANG": "ADQL", "REQUEST": "doQuery"}, timeout=120)
    r.raise_for_status()
    if b"<TABLE" not in r.content:  # HEASARC answers an empty result with no TABLE element
        return []
    t = parse_single_table(io.BytesIO(r.content)).to_table(use_names_over_ids=True)
    return [dict(zip(t.colnames, row, strict=True)) for row in t]


def _cone(table: str, *, cols: str, deg: float) -> str:
    where = f"CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{RA},{DEC},{deg}))=1"
    return f"SELECT {cols} FROM {table} WHERE {where}"


def _planck_ratio(lam_a: float, *, lam_b: float, t: float) -> float:
    xa, xb = 14388.0 / (lam_a * t), 14388.0 / (lam_b * t)
    return (lam_b / lam_a) ** 3 * math.expm1(xb) / math.expm1(xa)


def main() -> None:
    """Print each catalogue's row and what it says about dust before the event and activity."""
    cols = "designation,w1mpro,w2mpro,w3mpro,w3sigmpro,w3snr,w4mpro,w4sigmpro,ph_qual,cc_flags"
    aw = _tap("https://irsa.ipac.caltech.edu/TAP", query=_cone("allwise_p3as_psd", cols=cols, deg=3 / 3600))
    for r in aw:
        print("AllWISE:", ", ".join(f"{k} {v}" for k, v in r.items()))
    r = aw[0]
    phot_w3 = float(r["w1mpro"]) - W1_W3_PHOT
    phot_mjy = W3_ZP_JY * 1e3 * 10 ** (-0.4 * phot_w3)
    up = 10 ** (-0.4 * (float(r["w3mpro"]) - 2 * float(r["w3sigmpro"]))) * W3_ZP_JY * 1e3 - phot_mjy
    dust12 = F_W2_MJY * _planck_ratio(lam_a=12.0, lam_b=4.6, t=T_DUST)
    print(f"W3 photosphere {phot_w3:.2f} ({phot_mjy:.2f} mJy); 2010 excess at 12 um <= {up:.2f} mJy (2 sigma)")
    print(f"post-event {T_DUST:.0f} K dust with W2 excess {F_W2_MJY} mJy gives {dust12:.1f} mJy at 12 um, "
          f"{dust12 / max(up, 1e-9):.0f} times the 2010 limit")  # fmt: skip
    w4 = W4_ZP_JY * 1e3 * 10 ** (-0.4 * float(r["w4mpro"]))
    print(f"W4 upper limit {r['w4mpro']:.2f} ({w4:.1f} mJy); the {T_DUST:.0f} K dust gives "
          f"{F_W2_MJY * _planck_ratio(lam_a=22.0, lam_b=4.6, t=T_DUST):.1f} mJy at 22 um")  # fmt: skip
    for t in (627.0, 900.0):
        print(f"  at {t:.0f} K: {F_W2_MJY * _planck_ratio(lam_a=12.0, lam_b=4.6, t=t):.1f} mJy at 12 um")
    near = _tap(
        "https://heasarc.gsfc.nasa.gov/xamin/vo/tap",
        query=_cone("erass1main", cols="name,ra,dec,det_like_0", deg=30 / 3600),
    )
    cover = _tap("https://heasarc.gsfc.nasa.gov/xamin/vo/tap", query=_cone("erass1main", cols="name", deg=0.5))
    print(f"eRASS1: {len(near)} sources within 30 arcsec; {len(cover)} within 0.5 deg (coverage)")
    for r in near:
        print("  ", r)


if __name__ == "__main__":
    main()
