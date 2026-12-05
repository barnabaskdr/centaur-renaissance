"""Vet Ptolemy's brighter-then outliers against Hipparcos variability and duplicity flags, identification quality and
altitude from Alexandria; rules are frozen in probe.md."""

import math

import numpy as np

from star_fading.ranking.catalogue_outliers import TOP_SHARE, table
from star_fading.ranking.four_group_repeats import GROUPS, fit

ALEXANDRIA = 31.2
OBLIQUITY = 23 + 51 / 60  # Ptolemy's value, with his own ecliptic coordinates
LOW = 10.0


def sexagesimal(text: str) -> float:
    """Degrees from VizieR's ddd:mm.m or +dd:mm."""
    sign = -1 if text.startswith("-") else 1
    d, m = text.lstrip("+-").split(":")
    return sign * (float(d) + float(m) / 60)


def main() -> None:
    """Print each Ptolemy outlier's variability, duplicity, identification and altitude verdict."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    flags = {r["HIP"]: r for r in table("hip_flags")}
    rows = {r["HIP"]: r for r in table("ptolema") if r["HIP"]}
    hip, resid, _ = fit(spec=GROUPS["almagest"][0], colour=colour)
    sd = resid.std()
    kept = []
    for k in np.argsort(resid)[: int(np.ceil(TOP_SHARE * len(hip)))]:
        h, r, f = hip[k], rows[hip[k]], flags[hip[k]]
        lon, lat = math.radians(sexagesimal(r["Elon"])), math.radians(sexagesimal(r["Elat"]))
        e = math.radians(OBLIQUITY)
        dec = math.degrees(math.asin(math.sin(lat) * math.cos(e) + math.cos(lat) * math.sin(e) * math.sin(lon)))
        alt = 90 - abs(ALEXANDRIA - dec)
        reasons = [
            *(["variable " + f["HvarType"]] if f["HvarType"] not in ("", "C") else []),
            *(["double"] if f["MultFlag"] or f["CCDM"] else []),
            *(["identification " + r["I"]] if r["I"] != "1" else []),
        ]
        note = f"; low ({alt:.0f}°), identification less sure" if alt < LOW else ""
        print(f"HIP {h:>6} {resid[k] / sd:+.2f} sd, max altitude {alt:4.1f}°: {', '.join(reasons) or 'survives'}{note}")
        if not reasons:
            kept.append(h)
    print(f"survivors: {len(kept)} {kept}")


if __name__ == "__main__":
    main()
