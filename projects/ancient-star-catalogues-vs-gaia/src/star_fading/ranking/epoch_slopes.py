"""Fit each star's standardised residual against catalogue epoch and rank the five repeat candidates' slopes among
all stars in four or more catalogues; rules are frozen in probe.md."""

import numpy as np

from star_fading.ranking.catalogue_outliers import table
from star_fading.ranking.four_group_repeats import GROUPS, fit

EPOCH = {"ptolema": 137, "ulughbeg": 1437, "wilhiv": 1586, "Tycho-Brahe": 1598, "hevelius": 1690}
CANDIDATES = ["15197", "57632", "110672", "102532", "5737"]
MIN_CATALOGUES = 4
LINE = 0.95


def main() -> None:
    """Print the repeat candidates' epoch slopes and their ranks among all stars."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    points: dict[str, list[tuple[int, float]]] = {}
    for specs in GROUPS.values():
        for spec in specs:
            hip, resid, near = fit(spec=spec, colour=colour)
            z = resid / resid.std()
            for h, value in zip(hip, z, strict=True):
                if h in near:
                    points.setdefault(h, []).append((EPOCH[spec[0]], float(value)))
    slopes = {}
    for h, pts in points.items():
        if len(pts) >= MIN_CATALOGUES:
            t, z = np.array(pts).T
            slopes[h] = np.polyfit((t - 1500) / 1000, z, deg=1)[0]
    values = np.array(list(slopes.values()))
    print(
        f"{len(slopes)} stars in {MIN_CATALOGUES}+ catalogues; slope sd per millennium, median {np.median(values):+.2f}"
    )
    for h in CANDIDATES:
        if h not in slopes:
            print(f"  HIP {h}: in {len(points.get(h, []))} catalogues after cuts, not eligible")
            continue
        share = float(np.mean(values < slopes[h]))
        z = " ".join(f"{t}:{v:+.1f}" for t, v in sorted(points[h]))
        print(f"  HIP {h}: slope {slopes[h]:+.2f}, above {share:.1%} of stars, passes {share >= LINE}; z by epoch {z}")


if __name__ == "__main__":
    main()
