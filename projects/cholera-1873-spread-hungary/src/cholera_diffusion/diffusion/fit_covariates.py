"""Fit onset day on distance from Munkács with rail, river and town size beside it, under `docs/covariate_rule.md`.
OLS by least squares with t statistics from the residual variance, so the probe takes no new dependency.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.diffusion.fit_covariates PROBE_DIR
"""

import csv
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

NAMES = {"gc_km_seed": "km from Munkács", "on_rail_1872": "rail within 8 km", "river": "river within 10 km"}


def ols(y: np.ndarray, *, x: np.ndarray, labels: list[str]) -> list[tuple[str, float, float]]:
    """Fit y on x by least squares and return each label's coefficient and p-value."""
    design = np.column_stack([np.ones(len(y)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    dof = len(y) - design.shape[1]
    sigma2 = float(residual @ residual) / dof
    cov = sigma2 * np.linalg.inv(design.T @ design)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    return [
        (lab, float(b), float(2 * stats.t.sf(abs(ti), dof)))
        for lab, b, ti in zip(["intercept", *labels], beta, t, strict=False)
    ]


def report(title: str, *, rows: list[tuple[str, float, float]], n: int) -> None:
    """Print one fit's coefficients and p-values."""
    print(f"{title} (n={n})")
    for lab, b, p in rows:
        print(f"    {lab:<22} {b:+9.3f}  p={p:.4f}")


def main(probe: str) -> None:
    """Fit the frozen covariate models on the probe's diffusion table."""
    root = Path(probe)
    with (root / "out/diffusion_1873.tsv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["gc_km_seed"]]
    pop = {g["place"]: g["pop"] for g in yaml.safe_load((root / "data/gazette_towns.yaml").read_text()) if g["pop"]}
    pop["Debrecen"] = pop.pop("Debreczen")
    y = np.array([float(r["day"]) for r in rows])
    km = np.array([float(r["gc_km_seed"]) for r in rows])
    rail = np.array([1.0 if r["on_rail_1872"] == "1" else 0.0 for r in rows])
    river = np.array([1.0 if r["river"] else 0.0 for r in rows])
    report("simple   day ~ km", rows=ols(y, x=km[:, None], labels=["gc_km_seed"]), n=len(y))
    report(
        "model A  day ~ km + rail + river",
        rows=ols(y, x=np.column_stack([km, rail, river]), labels=list(NAMES)),
        n=len(y),
    )
    keep = [i for i, r in enumerate(rows) if r["place"] in pop]
    lp = np.array([np.log10(pop[rows[i]["place"]]) for i in keep])
    report(
        "simple   day ~ km, gazette towns", rows=ols(y[keep], x=km[keep][:, None], labels=["gc_km_seed"]), n=len(keep)
    )
    report(
        "model B  day ~ km + rail + river + log pop",
        rows=ols(
            y[keep], x=np.column_stack([km[keep], rail[keep], river[keep], lp]), labels=[*NAMES, "log10 population"]
        ),
        n=len(keep),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
