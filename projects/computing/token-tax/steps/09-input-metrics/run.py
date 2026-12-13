"""Closed ratios over DGT units every language has, fertility by language family, and input characters against English.

Closed counters recount chunks of only the all-language DGT units, through step 03's text-hash cache. The family check
and character ratio were added after registration (PROTOCOL.md deviations), so both are exploratory.
"""

import json
import os

import httpx
import polars as pl

from token_tax.config import ROOT, languages, models, params
from token_tax.corpus import cells, chunks, read_cell
from token_tax.counters import BASELINE, KEYS, Counter
from token_tax.store import WORK, step_dir, write_json

OPEN = WORK / "02-fertility" / "result.parquet"
CLOSED = WORK / "03-closed-count" / "result.parquet"
EXPENSIVE = ("semitic", "greek", "uralic", "baltic")


def corpus_units(open_counts: pl.DataFrame) -> pl.DataFrame:
    """Return one row per (source, lang, unit) with its words and characters, which no tokeniser changes."""
    return open_counts.select("source", "lang", "unit_id", "doc_id", "words", "chars").unique(
        subset=["source", "lang", "unit_id"]
    )


def shared_dgt_units(units: pl.DataFrame) -> list[str]:
    """Return the DGT unit IDs present in every DGT language, sorted."""
    dgt = units.filter(pl.col("source") == "dgt")
    total = dgt["lang"].n_unique()
    present = dgt.group_by("unit_id").agg(n=pl.col("lang").n_unique()).filter(pl.col("n") == total)
    return sorted(present["unit_id"].to_list())


def recount(*, shared: list[str]) -> tuple[pl.DataFrame, list[str]]:
    """Count each closed model's chunks of the all-language DGT units in every DGT language."""
    axis1 = params()["axis1"]
    dgt = {c.lang: {r["unit_id"]: r["text"] for r in read_cell(cell=c)} for c in cells() if c.source == "dgt"}
    groups = chunks(units=shared, texts=dgt["en"], limit=axis1["count_chunk_chars"])
    available = [m for m in models() if m.access == "closed" and KEYS[m.vendor or ""] in os.environ]
    rows, retired = [], []
    with httpx.Client(timeout=120) as client:
        for model in available:
            counter = Counter(
                client=client,
                model=model,
                rpm=axis1["rate_limit_rpm"][model.vendor],
                cache=WORK / "03-closed-count" / "cache" / model.key,
            )
            try:
                baseline = counter.cached(text=BASELINE)
                model_rows = [
                    {"model": model.key, "lang": lang, "chunk": n, "tokens": counter.cached(text=text) - baseline}
                    for lang, texts in dgt.items()
                    for n, text in enumerate("\n".join(texts[u] for u in group) for group in groups)
                ]
            except httpx.HTTPStatusError as err:
                # A vendor retiring a model from its count endpoint answers 404 for text not already cached.
                if err.response.status_code != 404:
                    raise
                print(f"⚠️ {model.key}: count endpoint retired, left out of the recount")
                retired.append(model.key)
                continue
            rows.extend(model_rows)
        print(
            f"✅ {len(available) - len(retired)} closed models recounted over {len(groups)} chunks of {len(shared)} units"
        )
    return pl.DataFrame(rows), retired


def shared_ratios(counts: pl.DataFrame) -> pl.DataFrame:
    """Return each closed model's DGT tokens relative to English over the all-language chunks."""
    english = counts.filter(pl.col("lang") == "en").select("model", "chunk", en="tokens")
    return (
        counts.join(english, on=["model", "chunk"])
        .group_by("model", "lang")
        .agg(ratio_all_shared=pl.col("tokens").sum() / pl.col("en").sum(), chunks=pl.len())
        .sort("model", "ratio_all_shared")
    )


def fertility(*, open_counts: pl.DataFrame, closed: pl.DataFrame, units: pl.DataFrame) -> pl.DataFrame:
    """Return NTREX tokens per word by model and EU language, closed counters taken over whole articles."""
    eu_words = [lang.iso for lang in languages() if lang.eu and lang.whitespace_words]
    words = units.filter(pl.col("source") == "ntrex").group_by("lang", "doc_id").agg(words=pl.col("words").sum())
    closed_part = (
        closed.filter(pl.col("source") == "ntrex", ~pl.col("chunk").str.contains("|", literal=True))
        .join(words, on=["lang", "doc_id"])
        .select("model", "lang", "tokens", "words")
    )
    open_part = open_counts.filter(pl.col("source") == "ntrex").select("model", "lang", "tokens", "words")
    return (
        pl.concat([open_part, closed_part])
        .filter(pl.col("lang").is_in(eu_words))
        .group_by("model", "lang")
        .agg(fertility=pl.col("tokens").sum() / pl.col("words").sum())
        .with_columns(rank=pl.col("fertility").rank(method="min").over("model").cast(pl.Int64))
        .sort("model", "rank")
    )


def family_order(fert: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return family mean fertility and rank per model, and whether English is lowest and expensive families top it."""
    family = pl.DataFrame(
        [{"lang": lang, "family": fam} for fam, langs in params()["axis1"]["families"].items() for lang in langs]
    )
    tagged = fert.join(family, on="lang")
    by_family = (
        tagged.group_by("model", "family")
        .agg(mean_fertility=pl.col("fertility").mean(), mean_rank=pl.col("rank").mean(), languages=pl.len())
        .sort("model", "mean_rank")
    )
    top = tagged.filter(pl.col("family").is_in(EXPENSIVE))["lang"].n_unique()
    per_model = (
        tagged.group_by("model")
        .agg(
            english_lowest=(pl.col("rank").filter(pl.col("lang") == "en") == 1).first(),
            expensive_in_top=(pl.col("family").is_in(EXPENSIVE) & (pl.col("rank") > pl.len() - top)).sum(),
            hungarian_rank_from_top=(pl.len() + 1 - pl.col("rank").filter(pl.col("lang") == "hu")).first(),
            most_expensive=pl.col("lang").sort_by("fertility").last(),
            languages=pl.len(),
        )
        .with_columns(top_slots=pl.lit(top))
        .sort("model")
    )
    return by_family, per_model


def ovcharov_families(fert: pl.DataFrame) -> pl.DataFrame:
    """Return family mean ranks from Ovcharov's fertility beside ours on the tokenisers both studies count."""
    family = pl.DataFrame(
        [{"lang": lang, "family": fam} for fam, langs in params()["axis1"]["families"].items() for lang in langs]
    )
    theirs = pl.read_csv(ROOT / "data" / "ovcharov_fertility.csv")
    rows = []
    for ours, name in params()["axis1"]["ovcharov_shared"].items():
        both = (
            fert.filter(pl.col("model") == ours)
            .select("lang", ours="fertility")
            .join(theirs.filter(pl.col("model") == name).select("lang", theirs="fertility"), on="lang")
            .join(family, on="lang")
            .with_columns(rank_ours=pl.col("ours").rank(), rank_theirs=pl.col("theirs").rank())
        )
        rows.append(
            both.group_by("family")
            .agg(pl.col("rank_ours").mean(), pl.col("rank_theirs").mean(), languages=pl.len())
            .with_columns(model=pl.lit(ours), ovcharov_model=pl.lit(name))
        )
    return pl.concat(rows).sort("model", "rank_theirs")


def char_ratios(units: pl.DataFrame) -> pl.DataFrame:
    """Return input characters relative to English by source and language, over shared units and all-language units."""
    english = units.filter(pl.col("lang") == "en").select("source", "unit_id", en="chars")
    joined = units.join(english, on=["source", "unit_id"])
    total = units.group_by("source").agg(n=pl.col("lang").n_unique())
    shared = (
        units.group_by("source", "unit_id")
        .agg(present=pl.col("lang").n_unique())
        .join(total, on="source")
        .filter(pl.col("present") == pl.col("n"))
        .select("source", "unit_id")
    )
    common = (
        joined.join(shared, on=["source", "unit_id"], how="semi")
        .group_by("source", "lang")
        .agg(char_ratio_all_shared=pl.col("chars").sum() / pl.col("en").sum(), units_all_shared=pl.len())
    )
    return (
        joined.group_by("source", "lang")
        .agg(char_ratio=pl.col("chars").sum() / pl.col("en").sum(), units=pl.len())
        .join(common, on=["source", "lang"], how="left")
        .sort("source", "char_ratio")
    )


def summary(*, ratios: pl.DataFrame, per_model: pl.DataFrame, chars: pl.DataFrame) -> dict:
    """Return the figures the write-up quotes: shared legal ratios per vendor, the order check and input lengths."""
    vendor = {m.key: m.vendor for m in models()}
    eu = [lang.iso for lang in languages() if lang.eu and lang.iso != "en"]
    legal = {}
    for model in sorted(ratios["model"].unique()) if ratios.height else []:
        rows = ratios.filter(pl.col("model") == model, pl.col("lang") != "en").sort("ratio_all_shared", descending=True)
        legal.setdefault(
            vendor[model],
            {
                "median": round(rows.select(pl.median("ratio_all_shared")).item(), 2),
                "most": [rows["lang"][0], round(rows["ratio_all_shared"][0], 2)],
                "least": [rows["lang"][-1], round(rows["ratio_all_shared"][-1], 2)],
                "hungarian": [
                    round(rows.filter(pl.col("lang") == "hu")["ratio_all_shared"][0], 2),
                    rows["lang"].to_list().index("hu") + 1,
                ],
            },
        )
    inputs = (
        chars.filter(pl.col("lang").is_in(eu))
        .group_by("source")
        .agg(
            low=pl.col("char_ratio").min().round(2),
            median=pl.col("char_ratio").median().round(2),
            high=pl.col("char_ratio").max().round(2),
            hungarian=pl.col("char_ratio").filter(pl.col("lang") == "hu").first().round(2),
        )
    )
    return {
        "legal_all_shared": legal,
        "tokenisers": per_model.height,
        "expensive_fill_top": per_model.filter(pl.col("expensive_in_top") == pl.col("top_slots"))["model"].to_list(),
        "expensive_fill_top_count": per_model.filter(pl.col("expensive_in_top") == pl.col("top_slots")).height,
        "english_not_lowest": per_model.filter(~pl.col("english_lowest"))["model"].to_list(),
        "hungarian_most_expensive": per_model.filter(pl.col("hungarian_rank_from_top") == 1)["model"].to_list(),
        "input_chars": {
            r["source"]: {k: v for k, v in r.items() if k != "source"} for r in inputs.iter_rows(named=True)
        },
    }


def main() -> None:
    """Write the shared-unit recount, fertility by family and character ratios, with a summary JSON."""
    open_counts = pl.read_parquet(OPEN)
    closed = pl.read_parquet(CLOSED)
    units = corpus_units(open_counts=open_counts)
    out = step_dir(step="09-input-metrics")
    shared = shared_dgt_units(units=units)
    counts, retired = recount(shared=shared)
    counts.write_parquet(out / "dgt_shared_counts.parquet")
    ratios = shared_ratios(counts=counts) if counts.height else pl.DataFrame()
    ratios.write_parquet(out / "dgt_shared_ratios.parquet")
    fert = fertility(open_counts=open_counts, closed=closed, units=units)
    fert.write_parquet(out / "fertility.parquet")
    by_family, per_model = family_order(fert=fert)
    by_family.write_parquet(out / "fertility_by_family.parquet")
    per_model.write_parquet(out / "fertility_order.parquet")
    ovcharov = ovcharov_families(fert=fert)
    ovcharov.write_parquet(out / "ovcharov_families.parquet")
    chars = char_ratios(units=units)
    chars.write_parquet(out / "char_ratios.parquet")
    figures = summary(ratios=ratios, per_model=per_model, chars=chars)
    meta = {"dgt_shared_units": len(shared), "retired_counters": retired, **figures}
    write_json(path=out / "meta.json", payload=meta)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        for name, frame in (
            ("dgt shared ratios", ratios),
            ("fertility order", per_model),
            ("ovcharov families", ovcharov),
            ("by family", by_family),
            ("char ratios", chars),
        ):
            print(f"📊 {name}\n{frame}")
    print(f"📊 summary\n{json.dumps(meta, indent=1)}")


if __name__ == "__main__":
    main()
