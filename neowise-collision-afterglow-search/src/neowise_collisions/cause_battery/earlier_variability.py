"""Run the frozen T7 earlier-variability test (probe.md "Cause battery"): pre-eclipse periods and SkyMapper dips.

A Lomb–Scargle peak with FAP < 0.001 is PERIODIC unless within 1% of one in 10 nearest field stars (G ±1 mag, 1–15′
off); SkyMapper uses unflagged epochs less filter median and image shift. Args: CACHE_DIR GAIA_DIR [SID RA DEC]"""

import csv
import math
import re
import sys
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq
from astropy.timeseries import LombScargle

TARGET = (6733428488637673984, 278.2758693, -36.1203545)
EDGE = 57825.0  # MJD of Gaia's first dimmed transit: only earlier data count
PMIN, PMAX = 0.5, 1000.0
FAP, AGREE = 1e-3, 0.01
N_FIELD, FIELD_DEG, MIN_DEG, DMAG = 10, 15 / 60, 1 / 60, 1.0  # MIN_DEG keeps a blend with the star out of the field
TOP_PEAKS = 50  # strongest qualifying peaks kept per light curve
MIN_POINTS = 20
ASASSN = "https://asassn-v3.ifa.hawaii.edu/v3/stars/Gaia%20DR3%20{}/lc"
ASAS3 = "https://www.astrouw.edu.pl/cgi-asas/asas_cgi_get_data?{},asas3"
ASAS3_MATCH_DEG = 15 / 3600  # one ASAS pixel
ASAS3_GRADES = {"A", "B"}
SM_TAP = "https://api.skymapper.nci.org.au/public/tap/sync"
SM_FIELD_DEG, SM_MIN_FIELD, DIP_SIGMA = 10 / 60, 5, 5.0
JD_MJD = 2400000.5

Star = tuple[int, float, float, float]
LC = tuple[np.ndarray, np.ndarray, np.ndarray]


def _sep(ra1: float, *, dec1: float, ra2: float, dec2: float) -> float:
    return math.hypot((ra1 - ra2) * math.cos(math.radians(dec2)), dec1 - dec2)


def _field(gaia_dir: Path, *, sid: int, ra: float, dec: float) -> tuple[Star, list[Star]]:
    rows: list[Star] = []
    for p in sorted(gaia_dir.glob("GaiaSource_*.parquet")):
        t = pq.read_table(p, columns=["source_id", "ra", "dec", "phot_g_mean_mag"]).to_pandas()
        near = t[np.hypot((t.ra - ra) * math.cos(math.radians(dec)), t.dec - dec) < FIELD_DEG]
        rows += [(int(r.source_id), float(r.ra), float(r.dec), float(r.phot_g_mean_mag)) for r in near.itertuples()]
    star = next(r for r in rows if r[0] == sid)
    field = [
        r
        for r in rows
        if r[0] not in (sid, TARGET[0])
        and abs(r[3] - star[3]) < DMAG
        and _sep(r[1], dec1=r[2], ra2=ra, dec2=dec) > MIN_DEG
    ]
    return star, sorted(field, key=lambda r: _sep(r[1], dec1=r[2], ra2=ra, dec2=dec))


def _get(url: str, *, cache: Path, params: dict | None = None) -> str | None:
    if not cache.exists():
        try:
            r = httpx.get(url, params=params, timeout=300, follow_redirects=True)
        except httpx.HTTPError as err:
            print(f"    fetch failed for {url}: {err}")
            return None
        if r.status_code != 200:
            print(f"    {url}: HTTP {r.status_code}")
            return None
        cache.write_text(r.text)
    return cache.read_text()


def _asassn(cache: Path, *, sid: int) -> LC | None:
    text = _get(ASASSN.format(sid), cache=cache / f"asassn_{sid}.csv", params={"format": "csv", "exclude_quality": "0"})
    if text is None:
        return None
    rows = list(csv.DictReader(x for x in text.splitlines() if not x.startswith("#")))
    if not rows or "bjd" not in rows[0]:
        return None
    out = []
    for cam in {(r["band"], r["camera"]) for r in rows}:
        c = [r for r in rows if (r["band"], r["camera"]) == cam and float(r["bjd"]) - JD_MJD < EDGE]
        if len(c) < MIN_POINTS:
            continue
        f = np.array([float(r["flux"]) for r in c])
        med = np.median(f)
        if med <= 0:
            continue
        out += [(float(r["bjd"]) - JD_MJD, float(r["flux"]) / med, float(r["flux_err"]) / med) for r in c]
    if len(out) < MIN_POINTS:
        return None
    a = np.array(out)
    return a[:, 0], a[:, 1], a[:, 2]


def _desig(ra: float, *, dec: float) -> str:
    h = ra / 15
    hh, mm = int(h), int((h % 1) * 60)
    ss = int(round(((h * 60) % 1) * 60, 6))
    dm = abs(dec) * 60
    return f"{hh:02d}{mm:02d}{ss:02d}{'-' if dec < 0 else '+'}{int(dm // 60):02d}{int(dm % 60 * 10) / 10:04.1f}"


def _asas3(cache: Path, *, ra: float, dec: float) -> LC | None:
    text = _get(ASAS3.format(_desig(ra, dec=dec)), cache=cache / f"asas3_{_desig(ra, dec=dec)}.txt")
    if text is None:
        return None
    out = []
    for block in text.split("#dataset=")[1:]:
        m = re.search(r"#cra=\s+([\d.]+).*\n#cdec=\s+(-?[\d.]+)", block)
        if m is None or _sep(float(m[1]) * 15, dec1=float(m[2]), ra2=ra, dec2=dec) > ASAS3_MATCH_DEG:
            continue
        pts = []
        for line in block.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            v = line.split()
            if len(v) >= 12 and v[11] in ASAS3_GRADES and float(v[1]) < 29:
                pts.append((float(v[0]) + 49999.5, float(v[1]), float(v[6])))
        if len(pts) < MIN_POINTS:
            continue
        a = np.array(pts)
        flux = 10 ** (-0.4 * (a[:, 1] - np.median(a[:, 1])))
        out += list(zip(a[:, 0], flux, flux * a[:, 2] * math.log(10) / 2.5, strict=True))
    if len(out) < MIN_POINTS:
        return None
    a = np.array(out)
    return a[:, 0], a[:, 1], a[:, 2]


def _peaks(lc: LC) -> list[tuple[float, float]]:
    t, f, e = lc
    ls = LombScargle(t, f, np.maximum(e, 1e-4))
    freq, power = ls.autopower(minimum_frequency=1 / PMAX, maximum_frequency=1 / PMIN, samples_per_peak=5)
    local = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] > power[2:])) + 1
    local = local[np.argsort(power[local])[::-1][:TOP_PEAKS]]
    faps = ls.false_alarm_probability(power[local], minimum_frequency=1 / PMAX, maximum_frequency=1 / PMIN)
    return [(1 / float(freq[i]), float(p)) for i, p in zip(local, faps, strict=True) if p < FAP]


def _lone(star: list[tuple[float, float]], *, field: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    return [(p, fap) for p, fap in star if not any(abs(q / p - 1) < AGREE for f in field for q, _ in f)]


def _periods(name: str, *, star_lc: LC | None, field_lcs: list[LC | None]) -> None:
    if star_lc is None:
        print(f"  {name}: no usable light curve for the star")
        return
    field = [_peaks(lc) for lc in field_lcs if lc is not None][:N_FIELD]
    star = _peaks(star_lc)
    print(
        f"  {name}: star {len(star_lc[0])} points before MJD {EDGE:.0f}, {len(star)} peaks at FAP < {FAP}; "
        f"{len(field)} field stars"
    )
    if len(field) < N_FIELD:
        print(f"    only {len(field)} of {N_FIELD} field stars usable")
    lone = _lone(star, field=field)
    for p, fap in star[:10]:
        print(f"    {p:.3f} d, FAP {fap:.1e}{'' if (p, fap) in lone else ' (in the field)'}")
    print(f"    → {'PERIODIC: ' + ', '.join(f'{p:.3f} d' for p, _ in lone) if lone else 'not periodic'}")
    hit = sum(bool(_lone(f, field=field[:i] + field[i + 1 :])) for i, f in enumerate(field))
    print(f"    the same rule calls {hit} of {len(field)} field stars PERIODIC against the other {len(field) - 1}")


def _tap(query: str) -> list[dict]:
    r = httpx.post(SM_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}, timeout=600)
    r.raise_for_status()
    return list(csv.DictReader(r.text.splitlines()))


def _skymapper(sid: int, *, ra: float, dec: float) -> None:
    me = _tap(f"SELECT object_id, i_psf FROM dr4.master WHERE gaia_dr3_id1 = {sid}")
    if not me or not me[0]["i_psf"]:
        print("  SkyMapper: no i-band master row for the star")
        return
    oid, mag = int(me[0]["object_id"]), float(me[0]["i_psf"])
    ids = [
        int(r["object_id"])
        for r in _tap(
            f"SELECT object_id FROM dr4.master WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), CIRCLE('ICRS', {ra}, {dec}, "
            f"{SM_FIELD_DEG})) AND i_psf BETWEEN {mag - DMAG} AND {mag + DMAG} AND gaia_dr3_id1 <> {TARGET[0]}"
        )
    ]
    ids = sorted(set(ids) | {oid})
    rows = _tap(
        "SELECT p.object_id, p.image_id, p.filter, p.mag_psf, p.flags, p.nimaflags, i.date FROM dr4.photometry p "
        f"JOIN dr4.images i ON p.image_id = i.image_id WHERE p.object_id IN ({','.join(map(str, ids))})"
    )
    rows = [r for r in rows if r["mag_psf"]]
    own = {
        k: float(np.median([float(r["mag_psf"]) for r in rows if (int(r["object_id"]), r["filter"]) == k]))
        for k in {(int(r["object_id"]), r["filter"]) for r in rows}
    }
    epochs = []
    for img in sorted({r["image_id"] for r in rows}):
        here = [r for r in rows if r["image_id"] == img]
        ref = [
            float(r["mag_psf"]) - own[int(r["object_id"]), r["filter"]]
            for r in here
            if int(r["object_id"]) != oid and r["flags"] == "0" and r["nimaflags"] == "0"
        ]
        mine = [r for r in here if int(r["object_id"]) == oid and r["flags"] == "0" and r["nimaflags"] == "0"]
        if mine and len(ref) >= SM_MIN_FIELD:
            m = mine[0]
            epochs.append(
                (float(m["date"]), float(m["mag_psf"]) - own[oid, m["filter"]] - float(np.median(ref)), m["filter"])
            )
    pre = np.array([m for d, m, _ in epochs if d < EDGE])
    if len(pre) < 5:
        print(f"  SkyMapper: {len(pre)} pre-event epochs with {SM_MIN_FIELD}+ field stars; untestable")
        return
    mid = float(np.median(pre))
    sig = 1.4826 * float(np.median(np.abs(pre - mid)))
    print(
        f"  SkyMapper, all filters: {len(epochs)} epochs ({len(pre)} before MJD {EDGE:.0f}), {len(ids) - 1} field stars, "
        f"robust σ {sig:.3f} mag"
    )
    dips = []
    for d, m, band in sorted(epochs):
        z = (m - mid) / sig
        print(f"    MJD {d:.2f} {band}: {m - mid:+.3f} mag ({z:+.1f}σ){' ← eclipse or after' if d >= EDGE else ''}")
        if d < EDGE and z > DIP_SIGMA:
            dips.append(d)
    print(f"    → {'PRE-EVENT DIP at MJD ' + ', '.join(f'{d:.2f}' for d in dips) if dips else 'no pre-event dip'}")


def main() -> None:
    """Print the ASAS-SN and ASAS-3 period calls and the SkyMapper dip call."""
    cache, gaia_dir = Path(sys.argv[1]), Path(sys.argv[2])
    cache.mkdir(parents=True, exist_ok=True)
    sid, ra, dec = (int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else TARGET
    star, field = _field(gaia_dir, sid=sid, ra=ra, dec=dec)
    print(f"T7 earlier variability: star {sid} G {star[3]:.2f}; {len(field)} field candidates")
    lcs = []
    for s in field:
        if sum(lc is not None for lc in lcs) == N_FIELD:
            break
        lcs.append(_asassn(cache, sid=s[0]))
    _periods("ASAS-SN V3", star_lc=_asassn(cache, sid=sid), field_lcs=lcs)
    lcs = []
    for s in field:
        if sum(lc is not None for lc in lcs) == N_FIELD:
            break
        lcs.append(_asas3(cache, ra=s[1], dec=s[2]))
    _periods("ASAS-3 V", star_lc=_asas3(cache, ra=ra, dec=dec), field_lcs=lcs)
    _skymapper(sid, ra=ra, dec=dec)


if __name__ == "__main__":
    main()
