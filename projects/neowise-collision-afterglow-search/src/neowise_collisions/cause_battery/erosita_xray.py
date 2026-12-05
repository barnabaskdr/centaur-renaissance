"""Run the exploratory eRASS1 X-ray check (probe.md "Battery amendment 2"), a substitute for T11b's missing GALEX UV.

eRASS1 main (0.2–2.3 keV, VizieR J/A+A/682/A34) through the CfA mirror, since CDS answers 404; with no source within
15″, the faintest detection within 30′ stands in as the flux limit. Usage: erosita_xray.py LUM_LSUN DIST_PC"""

import math
import sys

import httpx

RA, DEC = 278.2758693, -36.1203545
ASU = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
CATALOGUE = "J/A+A/682/A34/erass1-m"
MATCH_ARCSEC = 15
FIELD_ARCMIN = 30
ACTIVE_LOG = -4.5
LSUN = 3.828e33
PC_CM = 3.0857e18


def _fluxes(key: str, *, radius: int) -> list[float]:
    params = {"-source": CATALOGUE, "-c": f"{RA} {DEC}", key: str(radius), "-out": "MLFlux1", "-out.max": "9999"}
    r = httpx.get(ASU, params=params, timeout=120)
    r.raise_for_status()
    lines = [x.strip() for x in r.text.splitlines() if x.strip() and not x.startswith("#")]
    return [float(x) for x in lines[2:] if x[0].isdigit()]  # after the header and unit rows; mW/m² = erg/s/cm²


def main() -> None:
    """Print the eRASS1 match or limit as log L_X/L_bol and the exploratory call."""
    lum, dist = float(sys.argv[1]) * LSUN, float(sys.argv[2]) * PC_CM
    match, field = _fluxes(key="-c.rs", radius=MATCH_ARCSEC), _fluxes(key="-c.rm", radius=FIELD_ARCMIN)
    flux = max(match) if match else min(field)
    ratio = math.log10(flux * 4 * math.pi * dist**2 / lum)
    kind = "detected" if match else f"none within {MATCH_ARCSEC}″; limit from the faintest of {len(field)} within 30′"
    print(f"T11x eRASS1: {kind}, flux {flux:.2e} erg/s/cm², log L_X/L_bol {'' if match else '< '}{ratio:.2f}")
    if match:
        print(f"  → {'ACTIVE' if ratio > ACTIVE_LOG else 'not active'} (line {ACTIVE_LOG})")
    else:
        print(f"  → limit {'excludes' if ratio < ACTIVE_LOG else 'does not reach'} the {ACTIVE_LOG} activity line")


if __name__ == "__main__":
    main()
