"""Search the Harvard plate light curve of 6733428488637673984 (DASCH DR7) for earlier deep eclipses, frozen rule.

The star and 10 field stars of similar brightness run through one rule; a target candidate whose dates also fade in 3
or more field stars is a plate artefact. Usage: dasch_plate_eclipses.py OUT_DIR"""

import csv
import hashlib
import io
import json
import statistics as st
import sys
from pathlib import Path

import httpx

API = "https://api.starglass.cfa.harvard.edu/public/dasch/dr7"
TARGET = {"ref_number": 418330622360713, "gsc_bin_index": 34690085, "ref_text": "APASS_J183306.2-360713"}
RA, DEC, MAG = 278.275864, -36.120291, 13.23
# aflags bits 7-14 and 16 (1-based): background, plate quality, exposure matching, date, blends, rms, near limit, bin
BAD = sum(1 << b for b in (6, 7, 8, 9, 10, 11, 12, 13, 15))
BAD_LIMIT = (1 << 6) | (1 << 7) | (1 << 9)  # a non-detection counts only on a clean, dated plate
FAINT = 1.0  # mag below normal for a faint detection
DEEP = 1.5  # a non-detection's local limit this far below normal means the star was fainter
NORMAL_BAND = 0.5  # a detection within this of normal between faint points breaks a candidate
WINDOW = 120.0  # days
MIN_FAINT = 3
FIELD_N, FIELD_RADIUS, FIELD_DMAG, FIELD_MIN_MATCHES = 10, 1800.0, 0.5, 500
ARTEFACT_FIELD = 3


def _post(endpoint: str, *, payload: dict, cache: Path) -> list[str]:
    if not cache.exists():
        r = httpx.post(f"{API}/{endpoint}", json=payload, timeout=300)
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, list) or not data:
            raise ValueError(f"{endpoint} answered {str(data)[:200]!r}")
        cache.write_text(json.dumps(data))
    return json.loads(cache.read_text())


def _rows(lines: list[str]) -> list[dict]:
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def _field(out: Path) -> list[dict]:
    payload = {"refcat": "apass", "ra_deg": RA, "dec_deg": DEC, "radius_arcsec": FIELD_RADIUS}
    rows = _rows(_post("querycat", payload=payload, cache=out / "querycat_field.json"))
    ok = [
        r
        for r in rows
        if r["ref_text"] != TARGET["ref_text"]
        and abs(float(r["stdmag"] or 99) - MAG) <= FIELD_DMAG
        and int(r["num_matches"] or 0) >= FIELD_MIN_MATCHES
    ]
    ok.sort(key=lambda r: (float(r["ra_deg"]) - RA) ** 2 + (float(r["dec_deg"]) - DEC) ** 2)
    return ok[:FIELD_N]


def _curve(star: dict, *, out: Path) -> list[dict]:
    payload = {"refcat": "apass", "gsc_bin_index": int(star["gsc_bin_index"]), "ref_number": int(star["ref_number"])}
    return _rows(_post("lightcurve", payload=payload, cache=out / f"lc_{star['ref_number']}.json"))


# Return the normal level, the clean-point count and each candidate's (first JD, last JD, points).
def _events(rows: list[dict]) -> tuple[float, int, list[tuple[float, float, float]]]:
    det = [(float(r["date_jd"]), float(r["magcal_magdep"])) for r in rows
           if r["magcal_magdep"] and not int(r["aflags"] or 0) & BAD]  # fmt: skip
    normal = st.median(m for _, m in det)
    lim = [(float(r["date_jd"]), float(r["limiting_mag_local"])) for r in rows
           if not r["magcal_magdep"] and r["limiting_mag_local"] and not int(r["aflags"] or 0) & BAD_LIMIT]  # fmt: skip
    faint = sorted({t for t, m in det if m >= normal + FAINT} | {t for t, m in lim if m >= normal + DEEP})
    ok = sorted(t for t, m in det if abs(m - normal) <= NORMAL_BAND)
    events, i = [], 0
    while i < len(faint):
        j = i
        while j + 1 < len(faint) and faint[j + 1] - faint[i] <= WINDOW:
            j += 1
        group = faint[i : j + 1]
        nights = {round(t) for t in group}
        if len(group) >= MIN_FAINT and len(nights) >= 2 and not any(group[0] < t < group[-1] for t in ok):
            events.append((group[0], group[-1], len(group)))
            i = j + 1
        else:
            i += 1
    return normal, len(det) + len(lim), events


def main() -> None:
    """Print each star's normal level and candidates, and the target's candidates that survive the field test."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    target_rows = _curve(TARGET, out=out)
    sha = hashlib.sha256((out / f"lc_{TARGET['ref_number']}.json").read_bytes()).hexdigest()
    normal, n, events = _events(target_rows)
    print(f"target {TARGET['ref_text']}: {len(target_rows)} rows, {n} clean, normal {normal:.2f}, sha256 {sha}")
    jds = sorted(float(r["date_jd"]) for r in target_rows)
    print(f"  JD {jds[0]:.0f}-{jds[-1]:.0f}; candidates {len(events)}")
    field = _field(out)
    field_events = []
    for star in field:
        fn, fc, fe = _events(_curve(star, out=out))
        field_events.append(fe)
        print(f"field {star['ref_text']}: normal {fn:.2f}, {fc} clean, candidates {len(fe)}")
    for a, b, k in events:
        hits = sum(any(fa <= b + WINDOW and fb >= a - WINDOW for fa, fb, _ in fe) for fe in field_events)
        call = "artefact" if hits >= ARTEFACT_FIELD else "CANDIDATE"
        print(f"  JD {a:.1f}-{b:.1f} ({b - a:.0f} d, {k} faint points): {hits} field stars fade then -> {call}")


if __name__ == "__main__":
    main()
