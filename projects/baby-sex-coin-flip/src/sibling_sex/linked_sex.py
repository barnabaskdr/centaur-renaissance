"""Linked sex, frozen in probe.md 2026-12-07: 1900 sibships kept only if every child links to 1910 in the Census Tree.
links reads the openICPSR crosswalk into work/; build writes the kept and same-size reference sibships' child rows
for sibship_clustering.py, which computes their slopes unchanged; verdict applies the frozen reading to its outputs.
Arguments: links | build | verdict   (no paths: sibship_clustering parses argv[2] as an age cap on import)"""

import gzip
import json
import sys
import zipfile
from pathlib import Path

import polars as pl

from sibling_sex import sibship_clustering as sc

WORK, OUT = Path("work"), Path("out")
ZIP = OUT / "census-tree" / "ICPSR_193302-V1.1.zip"
X1900, X1910 = Path("dl/usa_00017.csv.gz"), Path("dl/usa_00018.csv.gz")  # us1900m and us1910m with HISTID
LINKS = WORK / "census_tree_1900_1910.parquet"
LINKED, REFERENCE = OUT / "linked_1900_1910.csv.gz", OUT / "reference_1900_1910.csv.gz"
KILL = 200_000  # frozen: void under this many linked sibships
CHILD_COLS = ["SERIAL", "PERNUM", "MOMLOC", "STEPMOM", "SEX", "AGE", "STATEFIP", "QSEX", "QAGE", "ENUMDIST"]


def links() -> None:
    """Write the 1900-1910 crosswalk's HISTID pairs, men's and women's files together, to work/."""
    WORK.mkdir(exist_ok=True)
    parts = []
    with zipfile.ZipFile(ZIP) as outer:
        for name in (n for n in outer.namelist() if n.endswith(".zip")):
            inner_path = WORK / Path(name).name
            with outer.open(name) as src, inner_path.open("wb") as dst:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
            with zipfile.ZipFile(inner_path) as inner:
                for csv in (n for n in inner.namelist() if n.endswith(".csv")):
                    with inner.open(csv) as f:
                        part = pl.read_csv(f, columns=["histid1900", "histid1910"], schema_overrides={
                            "histid1900": pl.String, "histid1910": pl.String})  # fmt: skip
                    print(f"{name} {csv}: {part.height:,} links")
                    parts.append(part)
            inner_path.unlink()
    d = pl.concat(parts)
    print(f"links {d.height:,}; distinct 1900 ids {d['histid1900'].n_unique():,}")
    d.write_parquet(LINKS)


def build() -> None:
    """Write the linked sibships' and the same-size reference sibships' child rows from the 1900 extract."""
    sc.MAX_CHILD_AGE = 12
    kids = sc.families(X1900, shuffle=False, extra=("PERNUM",)).with_columns(SERIAL=pl.col("mom") // 1000)
    ids = pl.read_csv(X1900, columns=["SERIAL", "PERNUM", "HISTID"], schema_overrides={
        "SERIAL": pl.Int64, "PERNUM": pl.Int64, "HISTID": pl.String})  # fmt: skip
    kids = kids.join(ids, on=["SERIAL", "PERNUM"], how="left")
    later = pl.read_csv(X1910, columns=["HISTID", "SEX"], schema_overrides={"HISTID": pl.String, "SEX": pl.Int64})
    xw = pl.read_parquet(LINKS).unique("histid1900", keep="none")  # a 1900 person with two 1910 links is unlinked
    kids = kids.join(xw, left_on="HISTID", right_on="histid1900", how="left").join(
        later.rename({"HISTID": "histid1910", "SEX": "seX1910"}), on="histid1910", how="left"
    )
    kids = kids.with_columns(
        linked=pl.col("seX1910").is_not_null(),
        mismatch=pl.col("seX1910").is_not_null() & (pl.col("seX1910") != 2 - pl.col("boy")),
    )
    per = kids.group_by("mom").agg(pl.first("n"), all_linked=pl.col("linked").all(), mismatch=pl.col("mismatch").any())
    mism = int(kids["mismatch"].sum())
    print(f"1900 sibships {per.height:,}; children {kids.height:,}, linked {int(kids['linked'].sum()):,}")
    print(f"links whose 1910 sex differs: {mism:,}, in {int(per['mismatch'].sum()):,} sibships")
    kept = per.filter(pl.col("all_linked") & ~pl.col("mismatch"))
    sizes = kept["n"].unique()
    ref = per.filter(pl.col("n").is_in(sizes.implode()))
    print(f"linked sibships kept {kept.height:,} (void under {KILL:,}); reference sibships {ref.height:,}")
    people = pl.read_csv(X1900, columns=CHILD_COLS, schema_overrides=dict.fromkeys(CHILD_COLS, pl.Int64)).filter(
        pl.col("MOMLOC") > 0
    )
    people = people.with_columns(mom=pl.col("SERIAL") * 1000 + pl.col("MOMLOC"))
    for moms, path in ((kept, LINKED), (ref, REFERENCE)):
        rows = people.join(moms.select("mom"), on="mom", how="semi").drop("mom")
        path.write_bytes(gzip.compress(rows.write_csv().encode(), compresslevel=3))
    (OUT / "linked_1900_1910_counts.json").write_text(
        json.dumps(
            {
                "sibships_1900": per.height,
                "kept": kept.height,
                "reference": ref.height,
                "mismatch_links": mism,
                "mismatch_sibships": int(per["mismatch"].sum()),
            },
            indent=1,
        )
    )


def verdict() -> None:
    """Apply the frozen reading to the linked, linked-shuffled and reference slopes and print the verdict."""
    r = {k: json.loads((OUT / f"sibs_{k}_1900_1910_max12{s}.json").read_text()) for k, s in
         (("linked", ""), ("reference", ""))}  # fmt: skip
    sh = json.loads((OUT / "sibs_linked_1900_1910_max12_shuffled.json").read_text())
    lo, hi = r["linked"]["ci95"]["beta"]
    point, ref = r["linked"]["point"]["beta"], r["reference"]["point"]["beta"]
    if r["linked"]["sibships"] < KILL:
        v = "void"
    elif hi < ref / 2:
        v = "keying error supported"
    elif lo > sh["ci95"]["beta"][1] and point >= ref / 2:
        v = "clustering survives"
    else:
        v = "inconclusive"
    print(f"linked slope {point:.4f} ({lo:.4f} to {hi:.4f}) over {r['linked']['sibships']:,} sibships; reference "
          f"{ref:.4f}, half {ref / 2:.4f}; linked shuffle interval {sh['ci95']['beta']}; verdict: {v}")  # fmt: skip


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["links"]:
            links()
        case ["build"]:
            build()
        case ["verdict"]:
            verdict()
        case _:
            sys.exit(__doc__)
