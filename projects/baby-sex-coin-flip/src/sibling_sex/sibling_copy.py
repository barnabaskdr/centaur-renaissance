"""Sibling-copy keying test, frozen in probe.md 2026-12-08: do 1900 sexes the 1910 census disputes copy the next-older
sibling's, and how large a slope could such copying make? Reads linked_build.py's cuts of the 1900 extract, Census Tree
links and 1910 sexes; writes out/sibling_copy.json and prints the frozen verdict.
Arguments: run   (no paths: sibship_clustering parses argv[2] as an age cap on import)"""

import json
import math
import sys
from pathlib import Path

import polars as pl

from sibling_sex import linked_build
from sibling_sex import sibship_clustering as sc

OUT = Path("out")
REFERENCE_SLOPE = 0.0089  # the 1900 slope at the 12-year cap, the linked test's reference
KILL = 10_000  # frozen: void under this many disputed children with a next-older sibling
LINK_PENALTY = 2  # frozen: a miscopied sex at most halves a child's chance of linking
Z = 1.96


def _wilson(*, k: int, n: int) -> tuple[float, float]:
    p, d = k / n, 1 + Z * Z / n
    mid, half = (p + Z * Z / (2 * n)) / d, Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return mid - half, mid + half


def _rate(*, kids: pl.DataFrame, m0: float, denominator: int) -> dict:
    k, n = int(kids["same"].sum()), kids.height
    q = [(c - m0) / (1 - m0) for c in (k / n, *_wilson(k=k, n=n))]  # copy share: point, then its 95% bounds
    e = [x * n / denominator for x in q]  # copy rate over the linked non-eldest children
    return {"disputes": n, "same_as_older": k, "c": k / n, "q": q[0], "e": e[0], "e_ci95": e[1:]}


def run() -> None:
    """Count disputed children who share the next-older sibling's 1900 sex, against every non-eldest child's share."""
    linked_build.cut()
    sc.MAX_CHILD_AGE = 12
    sc.pl = linked_build._Polars()  # ty: ignore[invalid-assignment]  # PERNUM is requested twice, as in linked_build
    kids = sc.families(linked_build.CUT_1900, shuffle=False, extra=("PERNUM",)).with_columns(
        SERIAL=pl.col("mom") // 1000, older=pl.col("boy").shift(1).over("mom")
    )
    ids = pl.read_csv(linked_build.CUT_1900, columns=["SERIAL", "PERNUM", "HISTID"], schema_overrides={
        "SERIAL": pl.Int64, "PERNUM": pl.Int64, "HISTID": pl.String})  # fmt: skip
    xw = pl.read_parquet(linked_build.CUT_LINKS).unique("histid1900", keep="none")
    later = pl.read_csv(linked_build.CUT_1910, schema_overrides={"HISTID": pl.String, "SEX": pl.Int64})
    kids = (
        kids.join(ids, on=["SERIAL", "PERNUM"], how="left")
        .join(xw, left_on="HISTID", right_on="histid1900", how="left")
        .join(later.rename({"HISTID": "histid1910", "SEX": "sex1910"}), on="histid1910", how="left")
        .filter(pl.col("order") > 0)
        .with_columns(
            same=pl.col("boy") == pl.col("older"),
            linked=pl.col("sex1910").is_not_null(),
            boy1910=pl.col("sex1910") == 1,
            tree_boy=pl.col("sex") == "Male",
        )
    )
    m0 = float(kids["same"].mean())  # ty: ignore[invalid-argument-type]
    linked = kids.filter(pl.col("linked"))
    disputes = linked.filter(pl.col("boy1910") != (pl.col("boy") == 1))
    tree_as_1900 = float((disputes["tree_boy"] == (disputes["boy"] == 1)).mean())  # ty: ignore[invalid-argument-type]
    informative = max(tree_as_1900, 1 - tree_as_1900) < 0.99
    net = _rate(kids=disputes, m0=m0, denominator=linked.height)
    sided = disputes.filter(pl.col("tree_boy") == pl.col("boy1910"))  # empty when the tree sex is the 1900 sex
    arb = _rate(kids=sided, m0=m0, denominator=linked.height) if informative else {"disputes": sided.height}
    tree = linked.filter(pl.col("family_tree") == 1)
    tree_net = _rate(kids=tree.filter(pl.col("boy1910") != (pl.col("boy") == 1)), m0=m0, denominator=tree.height)
    best = max([net, arb] if informative else [net], key=lambda r: r["e_ci95"][1])
    half = REFERENCE_SLOPE / 2
    if net["disputes"] < KILL:
        v = "void"
    elif LINK_PENALTY * best["e_ci95"][1] < half:
        v = "copy keying ruled out as the main source"
    elif best["e_ci95"][0] >= half:
        v = "copy keying can make half the slope or more"
    else:
        v = "inconclusive"
    res = {
        "non_eldest": kids.height,
        "m0": m0,
        "linked_non_eldest": linked.height,
        "tree_sex_as_1900_share": tree_as_1900,
        "tree_sex_informative": informative,
        "net": net,
        "arbitrated": arb,
        "tree_links_net": tree_net | {"linked_non_eldest": tree.height},
        "bound_used": "arbitrated" if best is arb else "net",
        "verdict": v,
    }
    (OUT / "sibling_copy.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(f"verdict: {v} (half the reference slope {half:.4f})")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["run"]:
            run()
        case _:
            sys.exit(__doc__)
