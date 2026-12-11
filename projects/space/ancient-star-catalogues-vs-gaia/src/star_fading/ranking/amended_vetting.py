"""Amended vetting of Ptolemy's brighter-then outliers: keep doubles and duplicity-induced variability, set aside
intrinsic variables and weak identifications; the amendment is dated in probe.md."""

import math

import numpy as np

from star_fading.ranking.catalogue_outliers import TOP_SHARE, table
from star_fading.ranking.four_group_repeats import GROUPS, fit
from star_fading.ranking.outlier_vetting import ALEXANDRIA, OBLIQUITY, sexagesimal

INTRINSIC = ("M", "U", "P", "R")


def main() -> None:
    """Print each Ptolemy outlier's verdict under the amended vetting rules."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    flags = {r["HIP"]: r for r in table("hip_flags")}
    rows = {r["HIP"]: r for r in table("ptolema") if r["HIP"]}
    hip, resid, _ = fit(spec=GROUPS["almagest"][0], colour=colour)
    kept = []
    for k in np.argsort(resid)[: int(np.ceil(TOP_SHARE * len(hip)))]:
        h, r, f = hip[k], rows[hip[k]], flags[hip[k]]
        lon, lat, e = (math.radians(x) for x in (sexagesimal(r["Elon"]), sexagesimal(r["Elat"]), OBLIQUITY))
        dec = math.degrees(math.asin(math.sin(lat) * math.cos(e) + math.cos(lat) * math.sin(e) * math.sin(lon)))
        reasons = [
            *(["variable " + f["HvarType"]] if f["HvarType"] in INTRINSIC else []),
            *(["identification " + r["I"]] if r["I"] != "1" else []),
        ]
        print(f"HIP {h:>6} max altitude {90 - abs(ALEXANDRIA - dec):4.1f}°: {', '.join(reasons) or 'survives'}")
        if not reasons:
            kept.append(h)
    print(f"survivors: {len(kept)} {kept}; θ Eridani kept: {'13847' in kept}")


if __name__ == "__main__":
    main()
