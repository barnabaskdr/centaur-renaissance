"""The Racka replication and the EU fertility ordering, computed from step 02's counts without re-tokenising anything.

Racka's published 47% was measured on its own validation documents, which are not public, so a different reduction
on this corpus is reported as a finding, and only a harness fault in step 02 stops the study. Ovcharov's per-model
fertility (SIB-200 news) is `data/ovcharov_fertility.csv`, from huggingface.co/datasets/overthelex/tokenizer-fertility-map
at revision 1ac1b4e9ec2c69ae122f92e9dd9b39c854c8bc88; it has no Romanian.
"""

import polars as pl

from token_tax.config import ROOT, languages, params
from token_tax.store import WORK, step_dir, write_json

FERTILITY = WORK / "02-fertility" / "result.parquet"
PUBLISHED_REDUCTION = 0.4696  # Racka paper: 3.1269 to 1.6584 tokens per word against Qwen3-4B


def racka_reduction(counts: pl.DataFrame) -> pl.DataFrame:
    """Return Racka's token reduction against Qwen3-4B per Hungarian source, over units both counted."""
    hungarian = counts.filter(pl.col("lang") == "hu", pl.col("model").is_in(["racka-4b", "qwen3-4b"]))
    wide = hungarian.pivot(on="model", index=["source", "unit_id"], values="tokens").drop_nulls()
    return (
        wide.group_by("source")
        .agg(racka=pl.col("racka-4b").sum(), base=pl.col("qwen3-4b").sum(), units=pl.len())
        .with_columns(reduction=1 - pl.col("racka") / pl.col("base"))
        .sort("source")
    )


def ordering(counts: pl.DataFrame) -> pl.DataFrame:
    """Return per-model fertility (tokens per word) by EU language on NTREX, ranked lowest first."""
    eu_words = [lang.iso for lang in languages() if lang.eu and lang.whitespace_words]
    return (
        counts.filter(pl.col("source") == "ntrex", pl.col("lang").is_in(eu_words))
        .group_by("model", "lang")
        .agg(fertility=pl.col("tokens").sum() / pl.col("words").sum())
        .with_columns(rank=pl.col("fertility").rank(method="min").over("model").cast(pl.Int32))
        .sort("model", "rank")
    )


def ovcharov_agreement(order: pl.DataFrame) -> list[dict]:
    """Return the Spearman correlation of our NTREX fertility with Ovcharov's per shared tokeniser."""
    theirs = pl.read_csv(ROOT / "data" / "ovcharov_fertility.csv")
    rows = []
    for ours, name in params()["axis1"]["ovcharov_shared"].items():
        both = order.filter(pl.col("model") == ours).join(theirs.filter(pl.col("model") == name), on="lang")
        rho = both.select(pl.corr("fertility", "fertility_right", method="spearman")).item()
        rows.append({"model": ours, "ovcharov_model": name, "languages": both.height, "spearman": rho})
    return rows


def main() -> None:
    """Write the gate verdict beside the full ordering table."""
    counts = pl.read_parquet(FERTILITY)
    tolerance = params()["axis1"]["gate_tolerance_pp"] / 100
    racka = racka_reduction(counts=counts)
    out = step_dir(step="04-validate")
    order = ordering(counts=counts)
    order.write_csv(out / "ordering.csv")
    write_json(
        path=out / "verdict.json",
        payload={
            "published_reduction": PUBLISHED_REDUCTION,
            "tolerance": tolerance,
            "by_source": [
                {**row, "within_tolerance": abs(row["reduction"] - PUBLISHED_REDUCTION) <= tolerance}
                for row in racka.to_dicts()
            ],
            "ovcharov_ordering": ovcharov_agreement(order=order),
            "reading": "a reduction outside tolerance on this corpus is a finding, not a harness fault",
        },
    )
    print(racka)


if __name__ == "__main__":
    main()
