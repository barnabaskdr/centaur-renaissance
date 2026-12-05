"""Print standardised residuals by catalogue epoch for named stars (descriptive, no test). Takes HIP numbers."""

import sys

from star_fading.ranking.catalogue_outliers import table
from star_fading.ranking.epoch_slopes import EPOCH
from star_fading.ranking.four_group_repeats import GROUPS, fit


def main(stars: list[str]) -> None:
    """Print each named star's residual in every catalogue by epoch."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    z: dict[str, dict[int, str]] = {h: {} for h in stars}
    for specs in GROUPS.values():
        for spec in specs:
            hip, resid, near = fit(spec=spec, colour=colour)
            for h, value in zip(hip, resid / resid.std(), strict=True):
                if h in z:
                    z[h][EPOCH[spec[0]]] = f"{value:+.1f}" + ("" if h in near else "*")
    for h in stars:
        print(f"HIP {h:>6}: " + "  ".join(f"{t}:{z[h].get(t, '  —')}" for t in sorted(EPOCH.values())))
    print("* outside the catalogue's position-offset cut")


if __name__ == "__main__":
    main(stars=sys.argv[1:])
