"""Post-hoc heterogeneity and transcriber tests the 2026-11-29 cold read asked for, on district_cluster_checks's
slopes: Cochran's Q, a weighted regression of the slope on transcriber and census year (t on the residual df), and
each census's slope against its shuffled slope as a direct difference. Run from the probe folder; reads the results'
referee_<extract>.json and sibs_<extract>_max12_shuffled.json."""

import json

import numpy as np
from scipy.stats import chi2, norm, t

from sibling_sex.listing_order import PARTNER
from sibling_sex.sibship_clustering import OUT

# 1950 came after listing_order froze; 1900 and 1910 use the HISTID re-extracts, whose districts are keyed by state
_REKEYED = {"usa_00005": "usa_00017", "usa_00004": "usa_00018"}
CENSUSES = {_REKEYED.get(k, k): v for k, v in PARTNER.items()} | {"usa_00016": ("1950", "Ancestry")}


def main() -> None:
    """Print each census's slope less its shuffled slope, Cochran's Q and the transcriber regression."""
    rows = []
    for ext, (year, who) in CENSUSES.items():
        path = OUT / f"referee_{ext}.json"
        if path.exists():
            b, lo, hi = json.loads(path.read_text())["cluster_ci95"]["beta"]
            rows.append((int(year), who == "LDS", b, (hi - lo) / (2 * norm.ppf(0.975))))
            sh = json.loads((OUT / f"sibs_{ext}_max12_shuffled.json").read_text())
            slo, shi = sh["ci95"]["beta"]
            diff, se = b - sh["point"]["beta"], np.hypot(rows[-1][3], (shi - slo) / (2 * norm.ppf(0.975)))
            print(f"{year}: slope less shuffled {diff:+.5f} (SE {se:.5f}, z {diff / se:.2f})")
    year, lds, b, se = (np.array(c, float) for c in zip(*rows, strict=True))
    w = 1 / se**2
    mean = (w * b).sum() / w.sum()
    q = (w * (b - mean) ** 2).sum()
    print(f"censuses {len(b)}; pooled slope {mean:.5f}; Q {q:.1f} on {len(b) - 1} df, p {chi2.sf(q, len(b) - 1):.2g}")
    for name, cols in (("LDS", [lds]), ("LDS + year", [lds, (year - 1900) / 10])):
        x = np.column_stack([np.ones_like(b), *cols])
        cov = np.linalg.inv(x.T @ (w[:, None] * x))
        coef = cov @ x.T @ (w * b)
        resid = (w * (b - x @ coef) ** 2).sum()
        dof = len(b) - x.shape[1]
        scale = max(resid / dof, 1.0)  # inflate the errors by the residual heterogeneity when it exceeds one
        z = coef[1] / np.sqrt(cov[1, 1] * scale)
        p = 2 * t.sf(abs(z), dof) if scale > 1 else 2 * norm.sf(abs(z))  # an estimated dispersion costs the df
        print(f"{name}: LDS shift {coef[1]:+.5f} (SE {np.sqrt(cov[1, 1] * scale):.5f}, p {p:.2g}); "
              f"residual Q {resid:.1f} on {dof} df")  # fmt: skip


if __name__ == "__main__":
    main()
