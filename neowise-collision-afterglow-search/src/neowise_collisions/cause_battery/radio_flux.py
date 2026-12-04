"""Run the frozen T14 radio test (probe.md "Cause battery"): RACS and EMU peak flux within 5″ of the star.

Each CASDA catalogue within 30′: a component within 5″ above 5σ is a RADIO SOURCE, else the limit is 3 times its median
noise there, as a spectral luminosity at the given distance. Args: OUT_DIR RA DEC DIST_PC"""

import csv
import io
import math
import sys
from pathlib import Path

import httpx

TAP = "https://casda.csiro.au/casda_vo_tools/tap/sync"
MATCH_DEG = 5 / 3600
FIELD_DEG = 0.5
SIGMA = 5.0
LIMIT_SIGMA = 3.0
PC_CM = 3.0857e18
MJY_CGS = 1e-26  # erg/s/cm²/Hz per mJy
# table: (ra, dec, peak, peak error, local noise); EMU has no noise column, so its rms_image stands in
TABLES = {
    "AS110.racs_low2_v02": ("ra", "dec", "peak_flux", "e_peak_flux", "noise"),
    "AS110.racs_mid_sources_v01": ("ra", "dec", "peak_flux", "e_peak_flux", "noise"),
    "AS110.racs_high_sources_v01": ("ra", "dec", "peak_flux", "e_peak_flux", "noise"),
    "AS101.emu_ps_catalog_v01": ("ra_deg", "dec_deg", "flux_peak", "flux_peak_err", "rms_image"),
}


def _query(out: Path, *, table: str, cols: tuple[str, ...], ra: float, dec: float) -> list[dict[str, str]]:
    cache = out / f"{table}.csv"
    if not cache.exists():
        adql = (
            f"SELECT {', '.join(cols)} FROM {table} WHERE 1=CONTAINS(POINT('ICRS', {cols[0]}, {cols[1]}), "
            f"CIRCLE('ICRS', {ra}, {dec}, {FIELD_DEG}))"
        )
        r = httpx.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, timeout=120)
        r.raise_for_status()
        cache.write_text(r.text)
    return list(csv.DictReader(io.StringIO(cache.read_text())))


def main() -> None:
    """Print each catalogue's match or limit and the call."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ra, dec, dist = map(float, sys.argv[2:5])
    print(f"T14 radio at {ra}, {dec}; luminosity at {dist:.0f} pc")
    calls = []
    for table, cols in TABLES.items():
        rows = _query(out, table=table, cols=cols, ra=ra, dec=dec)
        if not rows:
            print(f"  {table}: no component within {FIELD_DEG}°; not covered")
            continue
        sep = [
            math.hypot((float(r[cols[0]]) - ra) * math.cos(math.radians(dec)), float(r[cols[1]]) - dec) for r in rows
        ]
        noise = sorted(float(r[cols[4]]) for r in rows if r[cols[4]])
        rms = noise[len(noise) // 2]
        near = [(s, r) for s, r in zip(sep, rows, strict=True) if s < MATCH_DEG]
        lum = 4 * math.pi * (dist * PC_CM) ** 2 * MJY_CGS
        if near:
            s, r = min(near, key=lambda x: x[0])
            peak, err = float(r[cols[2]]), float(r[cols[3]])
            snr = peak / max(err, float(r[cols[4]]))
            call = "RADIO SOURCE" if snr > SIGMA else "below 5σ"
            calls.append(call)
            print(
                f"  {table}: component {s * 3600:.1f}″ off, peak {peak:.3f} ± {err:.3f} mJy/beam "
                f"(S/N {snr:.1f}; {peak * lum:.2e} erg/s/Hz) → {call}"
            )
            continue
        limit = LIMIT_SIGMA * rms
        print(
            f"  {table}: {len(rows)} components within {FIELD_DEG}°, none within 5″; median noise {rms:.3f} mJy/beam "
            f"→ 3σ limit {limit:.3f} mJy/beam, {limit * lum:.2e} erg/s/Hz"
        )
    print(f"  → {'RADIO SOURCE' if 'RADIO SOURCE' in calls else 'no radio source'}")


if __name__ == "__main__":
    main()
