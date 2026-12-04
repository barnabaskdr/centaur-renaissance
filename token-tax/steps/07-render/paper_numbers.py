"""Compute every figure the paper quotes from the step outputs and write them to `work/07-render/numbers.json`.

Output ratios pair each language's answer with English's to the same task on the same model, over answers that pass
the completion check; Hungarian's three runs are averaged per task first. A ratio is a sum over the paired tasks.
"""

import json

import polars as pl

from token_tax.config import languages
from token_tax.store import WORK, step_dir, write_json

EU = [lang.iso for lang in languages() if lang.eu and lang.iso != "en"]
COUNTERS = {"claude": "claude-opus-5-5", "gpt": "gpt-6.2-sol", "gemini": "gemini-4-hydrogen"}
ACT_TASKS = {"citizen", "letter", "obligations"}


def summary(frame: pl.DataFrame, *, col: str) -> dict | None:
    """Return the median, range and Hungarian's value and rank (most expensive first) of `col` over EU languages."""
    eu = frame.filter(pl.col("lang").is_in(EU)).sort(col, descending=True)
    langs = eu["lang"].to_list()
    if not langs:
        return None
    return {
        "median": eu[col].median(),
        "max": [langs[0], eu[col][0]],
        "min": [langs[-1], eu[col][-1]],
        "hu": eu.filter(pl.col("lang") == "hu")[col].item() if "hu" in langs else None,
        "hu_rank": langs.index("hu") + 1 if "hu" in langs else None,
        "languages": len(langs),
    }


def input_side() -> dict:
    """Return input ratios per counter and source, the open-tokeniser spread and Hungarian document costs."""
    ratios = pl.read_parquet(WORK / "05-derive" / "ratios.parquet")
    out: dict = {"closed": {}, "open": {}, "comparators": {}}
    for name, model in COUNTERS.items():
        out["closed"][name] = {
            source: summary(ratios.filter(pl.col("model") == model, pl.col("source") == source), col="ratio")
            for source in ("ntrex", "dgt", "eurlex")
        }
    closed = {m for m in ratios["model"].unique() if m.startswith(("claude", "gpt-6", "gemini"))}
    for model in sorted(set(ratios["model"].unique()) - closed):
        out["open"][model] = {
            source: summary(ratios.filter(pl.col("model") == model, pl.col("source") == source), col="ratio")
            for source in ("ntrex", "dgt", "eurlex")
        }
    # Turkish, Korean and Chinese are NTREX-only comparators outside the EU table.
    news = ratios.filter(pl.col("source") == "ntrex", pl.col("model").is_in([*COUNTERS.values(), *out["open"]]))
    for lang in ("tr", "ko", "zh"):
        out["comparators"][lang] = dict(
            news.filter(pl.col("lang") == lang).select("model", "ratio").sort("model").iter_rows()
        )
    docs = pl.read_parquet(WORK / "05-derive" / "result.parquet")
    out["documents"] = docs.filter(
        pl.col("lang").is_in(["en", "hu"]), pl.col("model").is_in(list(COUNTERS.values()))
    ).to_dicts()
    out["context_share_max"] = docs.sort("context_share", descending=True, nulls_last=True).head(1).to_dicts()
    out["rank_changes"] = pl.read_parquet(WORK / "05-derive" / "rank_changes.parquet").to_dicts()
    out["validate"] = json.loads((WORK / "04-validate" / "verdict.json").read_text())
    return out


def paired(answers: pl.DataFrame, *, run: str = "main") -> pl.DataFrame:
    """Return per (model, lang, kind) token sums against English's over tasks both answered and passed."""
    ok = answers.filter(pl.col("counts"), pl.col("run") == run).with_columns(
        task=pl.col("custom_id").str.split("-").list.get(1),
        reasoning=pl.col("reasoning_tokens"),
        total=pl.col("visible_tokens") + pl.col("reasoning_tokens"),
    )
    per_task = ok.group_by("model", "lang", "task").agg(
        pl.col("input_tokens", "visible_tokens", "reasoning", "total").mean()
    )
    english = (
        answers.filter(pl.col("counts"), pl.col("run") == "main", pl.col("lang") == "en")
        .with_columns(task=pl.col("custom_id").str.split("-").list.get(1), reasoning=pl.col("reasoning_tokens"))
        .with_columns(total=pl.col("visible_tokens") + pl.col("reasoning"))
        .select(
            "model",
            "task",
            en_input="input_tokens",
            en_visible="visible_tokens",
            en_reasoning="reasoning",
            en_total="total",
        )
    )
    joined = per_task.join(english, on=["model", "task"]).with_columns(
        kind=pl.when(pl.col("task").is_in(list(ACT_TASKS))).then(pl.lit("act")).otherwise(pl.lit("article"))
    )
    return joined.group_by("model", "lang", "kind").agg(
        tasks=pl.len(),
        input=pl.col("input_tokens").sum() / pl.col("en_input").sum(),
        visible=pl.col("visible_tokens").sum() / pl.col("en_visible").sum(),
        reasoning=pl.when(pl.col("en_reasoning").sum() > 0).then(
            pl.col("reasoning").sum() / pl.col("en_reasoning").sum()
        ),
        total=pl.col("total").sum() / pl.col("en_total").sum(),
        en_reasoning_share=pl.col("en_reasoning").sum() / pl.col("en_total").sum(),
    )


def output_side() -> dict:
    """Return generated-length ratios, the null-rule comparison, trace classes, failures and both side tests."""
    answers = pl.read_parquet(WORK / "06-output-side" / "result.parquet")
    ratios = pl.read_parquet(WORK / "05-derive" / "ratios.parquet")
    main = paired(answers=answers)
    out: dict = {"by_model": {}}
    for model in sorted(main["model"].unique()):
        mine = main.filter(pl.col("model") == model)
        entry: dict[str, dict] = {}
        for kind, source in (("article", "ntrex"), ("act", "eurlex")):
            part = mine.filter(pl.col("kind") == kind)
            inp = ratios.filter(pl.col("model") == model, pl.col("source") == source).select("lang", input="ratio")
            both = part.join(inp, on="lang").filter(pl.col("lang").is_in(EU))
            entry[kind] = {
                **{col: summary(part.drop_nulls(col), col=col) for col in ("total", "visible", "reasoning")},
                "en_reasoning_share": part["en_reasoning_share"].median(),
                "output_over_input_languages": both.filter(pl.col("total") > pl.col("input")).height,
                "input_median": both["input"].median(),
            }
        out["by_model"][model] = entry
    main_run = answers.filter(pl.col("run") == "main")
    failed = main_run.filter(~pl.col("counts")).with_columns(task=pl.col("custom_id").str.split("-").list.get(1))
    out["failed"] = {
        "total": failed.height,
        "answers": main_run.height,
        "by_task": dict(failed.group_by("task").len().iter_rows()),
        "by_model": dict(failed.group_by("model").len().iter_rows()),
        "truncated": main_run.filter(~pl.col("ended")).height,
        "wrong_language": main_run.filter(pl.col("detected_lang") != pl.col("lang")).height,
        "short": failed.filter(pl.col("detected_lang") == pl.col("lang"), pl.col("ended")).height,
        "headline_wrong_language": dict(
            failed.filter(pl.col("task") == "headline", pl.col("detected_lang") != pl.col("lang"))
            .group_by("lang", "detected_lang")
            .len()
            .select(pl.concat_str("lang", "detected_lang", separator=">"), "len")
            .iter_rows()
        ),
    }
    # How unevenly each task's visible length scales with the language, as the median over models of the IQR.
    ok = main_run.filter(pl.col("counts")).with_columns(task=pl.col("custom_id").str.split("-").list.get(1))
    en = ok.filter(pl.col("lang") == "en").select("model", "task", en="visible_tokens")
    spread = (
        ok.filter(pl.col("lang").is_in(EU))
        .join(en, on=["model", "task"])
        .with_columns(r=pl.col("visible_tokens") / pl.col("en"))
        .group_by("model", "task")
        .agg(iqr=pl.col("r").quantile(0.75) - pl.col("r").quantile(0.25), median=pl.col("r").median())
        .group_by("task")
        .agg(pl.col("iqr", "median").median())
        .sort("task")
    )
    out["task_spread"] = {t: {"iqr": i, "median": m} for t, i, m in spread.iter_rows()}
    out["trace_class"] = [
        {"model": m, "class": c, "share": n / t}
        for (m, c, n, t) in main_run.group_by("model", "trace_class")
        .len()
        .join(main_run.group_by("model").len().rename({"len": "t"}), on="model")
        .sort("model", "trace_class")
        .iter_rows()
    ]
    hu = main_run.filter(pl.col("lang") == "hu", pl.col("counts")).with_columns(
        task=pl.col("custom_id").str.split("-").list.get(1), total=pl.col("visible_tokens") + pl.col("reasoning_tokens")
    )
    out["hu_run_spread_cv_median"] = dict(
        hu.group_by("model", "task")
        .agg(cv=pl.col("total").std() / pl.col("total").mean())
        .group_by("model")
        .agg(pl.col("cv").median())
        .iter_rows()
    )
    instr = []
    for model in sorted(answers.filter(pl.col("run") == "english-instruction")["model"].unique()):
        cols = {}
        for col in ("visible_tokens", "reasoning_tokens"):
            means = {
                run: answers.filter(
                    pl.col("run") == run, pl.col("model") == model, pl.col("lang") == "hu", pl.col("counts")
                )[col]
                .cast(pl.Float64)
                .mean()
                for run in ("english-instruction", "main")
            }
            top, bottom = means["english-instruction"], means["main"]
            cols[col] = top / bottom if isinstance(top, float) and isinstance(bottom, float) and bottom else None
        instr.append({"model": model, **cols})
    out["instruction_language"] = instr
    effort = []
    for run in ("effort-low", "main", "effort-high"):
        for model in ("claude-sonnet-5-5", "gpt-6.2-sol", "gemini-4-hydrogen"):
            rows = answers.filter(pl.col("run") == run, pl.col("model") == model, pl.col("counts"))
            en, hu = (rows.filter(pl.col("lang") == lang) for lang in ("en", "hu"))
            effort.append(
                {
                    "run": run,
                    "model": model,
                    "visible_ratio": float(hu["visible_tokens"].sum() / hu.height)
                    / float(en["visible_tokens"].sum() / en.height),
                    "reasoning_en": en["reasoning_tokens"].mean(),
                    "reasoning_hu": hu["reasoning_tokens"].mean(),
                }
            )
    out["effort"] = effort
    return out


def spot_check() -> dict:
    """Return hand-check mark counts for the registered first draws and for the widened rest, in seeded order."""
    order = json.loads((WORK / "06-output-side" / "spot-check" / "items.json").read_text(encoding="utf-8"))
    rank = {item["key"]: n for n, item in enumerate(order)}
    marks = pl.read_csv(WORK.parent / "data" / "spot_check.csv").with_columns(
        n=pl.concat_str("custom_id", "model", separator="|").replace_strict(rank, default=None)
    )
    out = {}
    for name, part in (("registered", marks.filter(pl.col("n") < 20)), ("added", marks.filter(pl.col("n") >= 20))):
        out[name] = dict(part.filter(pl.col("mark").is_not_null()).group_by("mark").len().sort("mark").iter_rows())
    return out


def main() -> None:
    """Write numbers.json and print it."""
    numbers = {
        "input": input_side(),
        "output": output_side(),
        "spend": json.loads((WORK / "06-output-side" / "meta.json").read_text())["settled_usd"],
        "spot_check": spot_check(),
    }
    write_json(path=step_dir(step="07-render") / "numbers.json", payload=numbers)
    print(json.dumps(numbers, indent=1, default=str)[:200])


if __name__ == "__main__":
    main()
