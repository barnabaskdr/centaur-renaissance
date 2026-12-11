"""Legibility moderator, frozen in probe.md 2026-12-08: does the 1900 next-child slope fall as a district's adult-male
Census Tree link rate (a stand-in for legible handwriting) rises? Splits linked_build.py's 1900 sibships into five
equal-sibship groups by their district's link rate; writes out/legibility_moderator.json and prints the frozen verdict.
Arguments: run   (no paths: sibship_clustering parses argv[2] as an age cap on import)"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from sibling_sex import linked_build, linked_sex
from sibling_sex import sibship_clustering as sc

OUT = Path("out")
GROUPS = 5  # frozen: quintiles of sibships by district link rate
MIN_MEN = 50  # frozen: a district needs this many men aged 20-59 for a link rate
MEN_AGES = (20, 59)  # frozen: adults past school age, mostly household heads, before old-age mortality
MIN_COVER = 0.8  # frozen: void if under this share of sibships sit in districts with a rate
BOOT = 200  # mother-level Poisson bootstrap replicates, as in sibship_clustering.py
SEED = 20261208


def _rates() -> pl.DataFrame:
    men = (
        pl.scan_csv(linked_sex.X1900, schema_overrides={"HISTID": pl.String})
        .select("STATEFIP", "ENUMDIST", "SEX", "AGE", "HISTID")
        .filter((pl.col("SEX") == 1) & pl.col("AGE").is_between(*MEN_AGES))
    )
    one = pl.scan_parquet(linked_sex.LINKS).select(HISTID="histid1900", linked=pl.lit(1))  # one row per 1900 id
    return (
        men.join(one, on="HISTID", how="left")
        .group_by("STATEFIP", "ENUMDIST")
        .agg(men=pl.len(), rate=pl.col("linked").fill_null(0).mean())
        .filter(pl.col("men") >= MIN_MEN)
        .collect(engine="streaming")
    )


def _arrays(kids: pl.DataFrame) -> dict:
    fam = kids.group_by("mom", maintain_order=True).agg(n=pl.first("n"), k=pl.col("boy").sum())
    later = kids.with_columns(prev_k=pl.col("boy").cum_sum().over("mom") - pl.col("boy"), prev_n=pl.col("order"))
    later = later.filter(pl.col("order") >= 1).join(fam.with_row_index("i").select("mom", "i"), on="mom")
    f = {c: fam[c].to_numpy().astype(float) for c in ("n", "k")}
    return (
        f | {c: later[c].to_numpy().astype(float) for c in ("prev_n", "prev_k", "boy")} | {"mi": later["i"].to_numpy()}
    )


def _beta(a: dict, *, w: np.ndarray) -> float:
    return sc.stats(a["n"], k=a["k"], w=w, prev_n=a["prev_n"], prev_k=a["prev_k"], y=a["boy"], cw=w[a["mi"]])["beta"]


def run() -> None:
    """Fit the 1900 slope in each link-rate quintile and the trend across them, with mother-bootstrap intervals."""
    linked_build.cut()
    sc.MAX_CHILD_AGE = 12
    sc.pl = linked_build._Polars()  # ty: ignore[invalid-assignment]  # ENUMDIST is requested twice
    kids = sc.families(linked_build.CUT_1900, shuffle=False, extra=("STATEFIP", "ENUMDIST"))
    total = kids["mom"].n_unique()
    rates = _rates()
    kids = kids.join(rates, on=["STATEFIP", "ENUMDIST"], how="inner")
    moms = kids.group_by("mom").agg(rate=pl.first("rate")).sort("rate", "mom")
    moms = moms.with_columns(g=(pl.int_range(pl.len()) * GROUPS // pl.len()).cast(pl.Int32))
    kids = kids.join(moms.select("mom", "g"), on="mom").sort(["mom", "AGE"], descending=[False, True])
    cover = moms.height / total
    groups, arrays = [], []
    for g in range(GROUPS):
        a = _arrays(kids.filter(pl.col("g") == g))
        r = moms.filter(pl.col("g") == g)["rate"]
        arrays.append(a)
        groups.append({"sibships": len(a["n"]), "rate_min": r.min(), "rate_max": r.max(), "rate_median": r.median(),
                       "beta": _beta(a, w=np.ones_like(a["n"]))})  # fmt: skip
    rank = np.arange(GROUPS, dtype=float) - (GROUPS - 1) / 2
    trend = float(np.polyfit(rank, [g["beta"] for g in groups], 1)[0])
    rng = np.random.default_rng(SEED)
    boot = np.array([[_beta(a, w=rng.poisson(1.0, len(a["n"])).astype(float)) for a in arrays] for _ in range(BOOT)])
    for g, col in zip(groups, boot.T, strict=True):
        g["beta_ci95"] = [float(np.percentile(col, q)) for q in (2.5, 97.5)]
    trends = np.polyfit(rank, boot.T, 1)[0]
    ci = [float(np.percentile(trends, q)) for q in (2.5, 97.5)]
    if cover < MIN_COVER:
        v = "void"
    elif ci[1] < 0:
        v = "keying supported: the slope falls where handwriting links better"
    elif ci[0] > 0:
        v = "against keying: the slope rises where handwriting links better"
    else:
        v = "no trend"
    res = {"sibships": total, "covered": moms.height, "cover": cover, "groups": groups,
           "trend_per_group": trend, "trend_ci95": ci, "verdict": v}  # fmt: skip
    OUT.mkdir(exist_ok=True)
    (OUT / "legibility_moderator.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(f"verdict: {v}")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["run"]:
            run()
        case _:
            sys.exit(__doc__)
