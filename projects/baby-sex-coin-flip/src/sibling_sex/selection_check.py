"""Selection check, frozen in probe.md 2026-12-07: 1900 sibships kept if the mother links to 1910, scored on 1900 sexes.
mothers writes the kept sibships' child rows from linked_build's cut and the near-age link rates; verdict applies the
frozen reading to sibship_clustering.py's outputs on them. Arguments: mothers | verdict"""

import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

from sibling_sex import linked_build, linked_sex
from sibling_sex import sibship_clustering as sc

WORK, OUT = Path("work"), Path("out")
X1900_CSV = WORK / "x1900.csv"
KEPT = OUT / "mother_linked_1900_1910.csv.gz"
KILL = 1_000_000  # frozen: void under this many mother-linked sibships
REFERENCE_BETA = "sibs_reference_1900_1910_max12.json"


def _near_age(kids: pl.DataFrame) -> dict:
    pairs = kids.select("mom", "PERNUM", "AGE", "boy").join(
        kids.select("mom", PERNUM_o="PERNUM", AGE_o="AGE", boy_o="boy"), on="mom"
    )
    pairs = pairs.filter((pl.col("PERNUM") != pl.col("PERNUM_o")) & ((pl.col("AGE") - pl.col("AGE_o")).abs() <= 2))
    near = pairs.group_by("mom", "PERNUM").agg(same=(pl.col("boy") == pl.col("boy_o")).any())
    near = near.join(kids.select("mom", "PERNUM", "linked"), on=["mom", "PERNUM"])
    per = near.group_by("mom").agg(
        n_s=pl.col("same").sum(),
        l_s=(pl.col("same") & pl.col("linked")).sum(),
        n_o=(~pl.col("same")).sum(),
        l_o=(~pl.col("same") & pl.col("linked")).sum(),
    )
    a = {c: per[c].to_numpy().astype(float) for c in ("n_s", "l_s", "n_o", "l_o")}

    def rates(w: np.ndarray) -> tuple[float, float]:
        return (w @ a["l_s"]) / (w @ a["n_s"]), (w @ a["l_o"]) / (w @ a["n_o"])

    s, o = rates(np.ones(per.height))
    rng = np.random.default_rng(sc.SEED)
    diffs = [float(np.subtract(*rates(rng.poisson(1.0, per.height).astype(float)))) for _ in range(sc.BOOT)]
    return {"children_same_near": int(a["n_s"].sum()), "children_opposite_near": int(a["n_o"].sum()),
            "linked_share_same": float(s), "linked_share_opposite": float(o), "difference": float(s - o),
            "difference_ci95": [float(np.percentile(diffs, q)) for q in (2.5, 97.5)]}  # fmt: skip


def mothers() -> None:
    """Write the mother-linked sibships' child rows, their counts and the near-age link rates to out/."""
    sc.MAX_CHILD_AGE = 12
    sc.pl = linked_build._Polars()  # ty: ignore[invalid-assignment]  # families() reads PERNUM twice
    kids = sc.families(linked_build.CUT_1900, shuffle=False, extra=("PERNUM",)).with_columns(
        SERIAL=pl.col("mom") // 1000
    )
    ids = pl.read_csv(linked_build.CUT_1900, columns=["SERIAL", "PERNUM", "HISTID"], schema_overrides={
        "SERIAL": pl.Int64, "PERNUM": pl.Int64, "HISTID": pl.String})  # fmt: skip
    xw = pl.read_parquet(linked_build.CUT_LINKS).unique("histid1900", keep="none")
    later = pl.read_csv(linked_build.CUT_1910, columns=["HISTID"], schema_overrides={"HISTID": pl.String})
    xw = xw.join(later, left_on="histid1910", right_on="HISTID", how="semi")
    kids = kids.join(ids, on=["SERIAL", "PERNUM"], how="left").with_columns(
        linked=pl.col("HISTID").is_in(xw["histid1900"].implode())
    )
    if not X1900_CSV.exists():
        with gzip.open(linked_sex.X1900, "rb") as src, X1900_CSV.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 24)
    moms = kids.select("mom").unique().with_columns(SERIAL=pl.col("mom") // 1000, PERNUM=pl.col("mom") % 1000)
    mom_ids = (
        pl.scan_csv(X1900_CSV, schema_overrides={"HISTID": pl.String})
        .select(pl.col("SERIAL").cast(pl.Int64), pl.col("PERNUM").cast(pl.Int64), "HISTID")
        .join(moms.lazy(), on=["SERIAL", "PERNUM"], how="inner")
        .collect()
    )
    mom_links = (
        pl.scan_parquet(linked_sex.LINKS)
        .join(mom_ids.lazy().select("HISTID"), left_on="histid1900", right_on="HISTID", how="semi")
        .collect()
        .unique("histid1900", keep="none")
    )
    kept = mom_ids.filter(pl.col("HISTID").is_in(mom_links["histid1900"].implode())).select("mom")
    print(f"1900 sibships {moms.height:,}; mothers found {mom_ids.height:,}; mother-linked kept {kept.height:,} "
          f"(void under {KILL:,})")  # fmt: skip
    people = pl.read_csv(
        linked_build.CUT_1900,
        columns=linked_sex.CHILD_COLS,
        schema_overrides=dict.fromkeys(linked_sex.CHILD_COLS, pl.Int64),
    ).with_columns(mom=pl.col("SERIAL") * 1000 + pl.col("MOMLOC"))
    rows = people.join(kept, on="mom", how="semi").drop("mom")
    KEPT.write_bytes(gzip.compress(rows.write_csv().encode(), compresslevel=3))
    near = _near_age(kids)
    print(json.dumps(near, indent=1))
    (OUT / "mother_linked_1900_1910_counts.json").write_text(
        json.dumps(
            {"sibships_1900": moms.height, "mothers_found": mom_ids.height, "kept": kept.height, "near_age": near},
            indent=1,
        )
    )
    X1900_CSV.unlink()


def verdict() -> None:
    """Apply the frozen reading to the mother-linked, its shuffle and the reference slopes and print the verdict."""
    r = json.loads((OUT / "sibs_mother_linked_1900_1910_max12.json").read_text())
    sh = json.loads((OUT / "sibs_mother_linked_1900_1910_max12_shuffled.json").read_text())
    ref = json.loads((OUT / REFERENCE_BETA).read_text())["point"]["beta"]
    lo, hi = r["ci95"]["beta"]
    if r["sibships"] < KILL:
        v = "void"
    elif hi < ref / 2:
        v = "family selection alone removes the clustering"
    elif lo > ref / 2 and lo > sh["ci95"]["beta"][1]:
        v = "family selection alone does not remove the clustering"
    else:
        v = "inconclusive"
    print(f"mother-linked slope {r['point']['beta']:.4f} ({lo:.4f} to {hi:.4f}) over {r['sibships']:,} sibships; "
          f"reference {ref:.4f}, half {ref / 2:.4f}; shuffle interval {sh['ci95']['beta']}; verdict: {v}")  # fmt: skip


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["mothers"]:
            mothers()
        case ["verdict"]:
            verdict()
        case _:
            sys.exit(__doc__)
