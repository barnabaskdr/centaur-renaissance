"""Listing order against birth order: does a child's sex follow the sibling written above it, or the one born before it?
Same sibships as sibship_clustering at the 12-or-under cap; only children whose two predecessors differ are fitted.
Rules frozen in probe.md beforehand. Writes only aggregates to out/.
Arguments: EXTRACT_CSV | pool   (run from the probe folder)"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

OUT = Path("out")
MAX_CHILD_AGE = 12
BOOT, SEED = 200, 20261124
# IPUMS full-count partner per extract (usa.ipums.org/usa/full_count.shtml): LDS Church for 1850 and 1880
PARTNER = {
    "usa_00011": ("1850", "LDS"),
    "usa_00012": ("1860", "Ancestry"),
    "usa_00013": ("1870", "Ancestry"),
    "usa_00003": ("1880", "LDS"),
    "usa_00005": ("1900", "Ancestry"),
    "usa_00004": ("1910", "Ancestry"),
    "usa_00009": ("1920", "Ancestry"),
    "usa_00007": ("1930", "Ancestry"),
    "usa_00008": ("1940", "Ancestry"),
}


def children(src: Path) -> pl.DataFrame:
    """Kept children with birth-order and line-order predecessor sexes, as in sibship_clustering's sibship rules."""
    cols = ["SERIAL", "PERNUM", "MOMLOC", "STEPMOM", "SEX", "AGE"]
    cols += [c for c in ("QSEX", "QAGE") if c in pl.read_csv(src, n_rows=1).columns]
    kids = pl.read_csv(src, columns=cols, schema_overrides=dict.fromkeys(cols, pl.Int64)).filter(
        (pl.col("MOMLOC") > 0)
        & (pl.col("STEPMOM") == 0)
        & (pl.col("AGE") <= MAX_CHILD_AGE)
        & pl.col("SEX").is_in([1, 2])
    )
    kids = kids.with_columns(
        mom=pl.col("SERIAL") * 1000 + pl.col("MOMLOC"),
        boy=(pl.col("SEX") == 1).cast(pl.Int8),
        allocated=(pl.col("QSEX") + pl.col("QAGE") > 0) if "QSEX" in cols else pl.lit(False),
    ).select("mom", "PERNUM", "AGE", "boy", "allocated")
    per = kids.group_by("mom").agg(n=pl.len(), ages=pl.col("AGE").n_unique(), alloc=pl.col("allocated").any())
    keep = per.filter((pl.col("n") >= 2) & (pl.col("n") == pl.col("ages")) & ~pl.col("alloc"))
    kids = kids.join(keep.select("mom"), on="mom")
    kids = kids.sort(["mom", "AGE"], descending=[False, True]).with_columns(
        b_prev=pl.col("PERNUM").shift(1).over("mom"), b_boy=pl.col("boy").shift(1).over("mom")
    )
    kids = kids.sort(["mom", "PERNUM"]).with_columns(
        l_prev=pl.col("PERNUM").shift(1).over("mom"), l_boy=pl.col("boy").shift(1).over("mom")
    )
    out_of_order = kids.group_by("mom").agg((pl.col("b_prev") != pl.col("l_prev")).any().alias("x"))["x"].mean()
    print(f"sibships {keep.height:,}; share listed out of birth order {out_of_order:.4f}")
    return kids.filter(
        pl.col("b_prev").is_not_null() & pl.col("l_prev").is_not_null() & (pl.col("b_prev") != pl.col("l_prev"))
    )


def fit(y: np.ndarray, *, xb: np.ndarray, xl: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted OLS of a child's sex on its birth and line predecessors' sexes, both centred at a half."""
    x = np.column_stack([np.ones_like(y), xb - 0.5, xl - 0.5])
    beta = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (w * y))
    return float(beta[1]), float(beta[2])


def run(src: Path) -> None:
    """Fit sex on the listing and birth predecessors' sexes for one extract and write the result."""
    d = children(src)
    y, xb, xl = (d[c].to_numpy().astype(float) for c in ("boy", "b_boy", "l_boy"))
    _, mi = np.unique(d["mom"].to_numpy(), return_inverse=True)
    point = fit(y, xb=xb, xl=xl, w=np.ones_like(y))
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(BOOT):
        w = rng.poisson(1.0, mi.max() + 1).astype(float)[mi]
        boots.append(fit(y, xb=xb, xl=xl, w=w))
    b = np.array(boots)
    diff = b[:, 1] - b[:, 0]
    ci = {k: [float(np.percentile(v, q)) for q in (2.5, 97.5)] for k, v in
          (("birth", b[:, 0]), ("line", b[:, 1]), ("line_minus_birth", diff))}  # fmt: skip
    year, partner = PARTNER[src.name.split(".")[0]]
    lo_b, hi_b, lo_l, hi_l = *ci["birth"], *ci["line"]
    reading = "listing" if lo_l > hi_b else "birth" if lo_b > hi_l else "undecided"
    res = {"census": year, "partner": partner, "children": len(y), "birth": point[0], "line": point[1],
           "line_minus_birth": point[1] - point[0], "line_minus_birth_se": float(diff.std(ddof=1)), "ci95": ci,
           "reading": reading}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"adjacency_{src.name.split('.')[0]}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def pool() -> None:
    """Inverse-variance pool of line minus birth over each partner's censuses."""
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("adjacency_usa_*.json"))]
    for partner in ("Ancestry", "LDS"):
        r = [x for x in rows if x["partner"] == partner]
        w = np.array([1 / x["line_minus_birth_se"] ** 2 for x in r])
        est = float((w * np.array([x["line_minus_birth"] for x in r])).sum() / w.sum())
        se = float(1 / np.sqrt(w.sum()))
        print(
            f"{partner}: {len(r)} censuses; line minus birth {est:.4f} ({est - 1.96 * se:.4f} to {est + 1.96 * se:.4f})"
        )


if __name__ == "__main__":
    pool() if sys.argv[1] == "pool" else run(Path(sys.argv[1]))
