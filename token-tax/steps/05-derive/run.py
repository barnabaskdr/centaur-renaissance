"""Turn step 02 and 03 counts into ratios to English, tokens per document, context share and cost per document.

Ratios use units present in both languages, and again units present in all. DGT supplies ratios only, being aligned
segments. A model with a row in `prices.yaml` is costed as bought API access, and one without as self-hosting, in tokens.
"""

import io

import polars as pl

from token_tax.config import prices
from token_tax.store import WORK, step_dir, write_atomic

OPEN = WORK / "02-fertility" / "result.parquet"
CLOSED = WORK / "03-closed-count" / "result.parquet"
CLOSED_SCHEMA = {
    "model": pl.String,
    "source": pl.String,
    "lang": pl.String,
    "chunk": pl.String,
    "doc_id": pl.String,
    "complete": pl.Boolean,
    "tokens": pl.Int64,
}


def units(open_counts: pl.DataFrame, closed_counts: pl.DataFrame) -> pl.DataFrame:
    """Stack the open and closed counts as (model, source, lang, unit, doc_id, tokens), where a closed unit is one counted request."""
    open_part = open_counts.select("model", "source", "lang", unit="unit_id", doc_id="doc_id", tokens="tokens")
    closed_part = closed_counts.filter(pl.col("complete")).select(
        "model", "source", "lang", unit="chunk", doc_id="doc_id", tokens="tokens"
    )
    return pl.concat([open_part, closed_part])


def ratios(table: pl.DataFrame) -> pl.DataFrame:
    """Return tokens relative to English over units each language shares with English, and over units all share."""
    keys = ["model", "source", "unit"]
    english = table.filter(pl.col("lang") == "en").select(*keys, en="tokens")
    joined = table.join(english, on=keys, how="inner")
    languages = table.group_by("model", "source").agg(total=pl.col("lang").n_unique())
    shared = (
        table.group_by(keys)
        .agg(present=pl.col("lang").n_unique())
        .join(languages, on=["model", "source"])
        .filter(pl.col("present") == pl.col("total"))
    )
    common = (
        joined.join(shared.select(keys), on=keys, how="semi")
        .group_by("model", "source", "lang")
        .agg(ratio_all_shared=pl.col("tokens").sum() / pl.col("en").sum(), units_all_shared=pl.len())
    )
    return (
        joined.group_by("model", "source", "lang")
        .agg(ratio=pl.col("tokens").sum() / pl.col("en").sum(), units=pl.len())
        .join(common, on=["model", "source", "lang"], how="left")
        .sort("model", "source", "ratio")
    )


def documents(table: pl.DataFrame) -> pl.DataFrame:
    """Return mean tokens, context share and input cost per whole document, with output and cache rates beside."""
    rows = prices()
    rates = pl.DataFrame(
        {
            "model": list(rows),
            "input_usd_per_mtok": [p.input for p in rows.values()],
            "output_usd_per_mtok": [p.output for p in rows.values()],
            "cache_write_usd_per_mtok": [p.cache_write for p in rows.values()],
            "cache_read_usd_per_mtok": [p.cache_read for p in rows.values()],
            "context_window": [p.context_window for p in rows.values()],
            "priced_on": [p.priced_on for p in rows.values()],
        },
        schema_overrides={"cache_write_usd_per_mtok": pl.Float64, "cache_read_usd_per_mtok": pl.Float64},
    )
    return (
        table.filter(pl.col("source") != "dgt", ~pl.col("unit").str.contains("|", literal=True))
        .group_by("model", "source", "lang", "doc_id")
        .agg(tokens=pl.col("tokens").sum())
        .group_by("model", "source", "lang")
        .agg(documents=pl.len(), tokens_per_document=pl.col("tokens").mean())
        .join(rates, on="model", how="left")
        .with_columns(
            usd_per_document=pl.col("tokens_per_document") * pl.col("input_usd_per_mtok") / 1_000_000,
            context_share=pl.col("tokens_per_document") / pl.col("context_window"),
            basis=pl.when(pl.col("input_usd_per_mtok").is_null()).then(pl.lit("self-host")).otherwise(pl.lit("buy")),
        )
        .sort("model", "source", "lang")
    )


def rank_changes(docs: pl.DataFrame) -> pl.DataFrame:
    """Return priced model pairs whose order by per-token price reverses when priced per document."""
    priced = docs.filter(pl.col("basis") == "buy")
    pairs = priced.join(priced, on=["source", "lang"], suffix="_b").filter(pl.col("model") < pl.col("model_b"))
    return pairs.filter(
        (pl.col("input_usd_per_mtok") - pl.col("input_usd_per_mtok_b")).sign()
        == -(pl.col("usd_per_document") - pl.col("usd_per_document_b")).sign(),
        pl.col("input_usd_per_mtok") != pl.col("input_usd_per_mtok_b"),
    ).select("source", "lang", "model", "model_b", "usd_per_document", "usd_per_document_b")


def main() -> None:
    """Write ratios, document costs and rank changes, with `result.parquet` (the document table) last."""
    # Without vendor keys step 03 counts nothing, and the closed counts are simply absent here.
    closed = pl.read_parquet(CLOSED)
    open_counts = pl.read_parquet(OPEN)
    table = (
        units(open_counts=open_counts, closed_counts=closed)
        if closed.height
        else units(open_counts=open_counts, closed_counts=pl.DataFrame(schema=CLOSED_SCHEMA))
    )
    out = step_dir(step="05-derive")
    (out / "result.parquet").unlink(missing_ok=True)
    ratios(table=table).write_parquet(out / "ratios.parquet")
    docs = documents(table=table)
    rank_changes(docs=docs).write_parquet(out / "rank_changes.parquet")
    buffer = io.BytesIO()
    docs.write_parquet(buffer)
    write_atomic(path=out / "result.parquet", data=buffer.getvalue())
    print(docs)


if __name__ == "__main__":
    main()
