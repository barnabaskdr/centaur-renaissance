"""Per-call input, visible and hidden-reasoning tokens by EU language against English, from clembench's request logs.

An episode is game, experiment and instance. A language pairs with English on the episodes both finished, and a ratio
is the sum of episode means over the sum of English's, with a bootstrap over episodes stratified by game. The logs are a
sparse, blobless checkout at the pinned commit in `refdata/sources/`, fetched on first run (about 2.3 GB).
"""

import io
import json
import re
import subprocess
import time
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np
import polars as pl

from token_tax.config import ROOT, languages, params
from token_tax.store import step_dir, write_atomic, write_json

RUNS = ROOT / "refdata" / "sources" / "clembench-multilingual-runs"
KINDS = ("input", "visible", "reasoning")


def fetch(*, repo: str, commit: str, models: list[str]) -> None:
    """Check out only the named models' player request logs at the pinned commit."""
    if not (RUNS / ".git").exists():  # without it, git -C walks up into an enclosing repo and resets its checkout
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", repo, str(RUNS)], check=True)
    patterns = [f"/results_*/{model}/**/player_*.requests.json" for model in models]
    subprocess.run(["git", "-C", str(RUNS), "sparse-checkout", "set", "--no-cone", *patterns], check=True)
    subprocess.run(["git", "-C", str(RUNS), "checkout", "--quiet", commit], check=True)


def tokens(response: dict) -> tuple[int, int, int] | None:
    """(input, visible, reasoning), where GPT's completion_tokens and Opus's output_tokens include the reasoning."""
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    if "prompt_tokens" in usage:
        hidden = usage["completion_tokens_details"]["reasoning_tokens"]
        return usage["prompt_tokens"], usage["completion_tokens"] - hidden, hidden
    if "input_tokens" in usage:
        hidden = usage["output_tokens_details"]["thinking_tokens"]
        return usage["input_tokens"], usage["output_tokens"] - hidden, hidden
    return None


def episodes(*, lang: str, model: str) -> tuple[dict[tuple, np.ndarray], int]:
    """Return each finished episode's mean tokens per call, and the count of calls that carry no usage."""
    calls = defaultdict(list)
    unusable = 0
    for path in (RUNS / f"results_{lang}" / model).glob("*/*/instance_*/player_*.requests.json"):
        game, experiment, instance = path.parts[-4:-1]
        key = (game, re.sub(rf"_{lang}$", "", experiment), instance)
        for call in json.loads(path.read_text(encoding="utf-8"))["calls"]:
            counted = tokens(call["call"]["raw_response_obj"])
            if counted is None:
                unusable += 1
            else:
                calls[key].append(counted)
    return {key: np.mean(rows, axis=0) for key, rows in calls.items()}, unusable


def ratio(
    *, lang: dict, en: dict, keys: list[tuple], rng: np.random.Generator, draws: int
) -> list[tuple[float, float, float]]:
    """Return per kind the paired ratio and its 95% bootstrap interval, resampling episodes within each game."""
    x, y = (np.array([side[key] for key in keys]) for side in (lang, en))
    games = np.array([key[0] for key in keys])
    strata = [np.flatnonzero(games == game) for game in sorted(set(games))]
    picks = np.concatenate([rng.choice(idx, (draws, len(idx))) for idx in strata], axis=1)
    boot = x[picks].sum(axis=1) / y[picks].sum(axis=1)
    point = x.sum(axis=0) / y.sum(axis=0)
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return list(zip(point.tolist(), low.tolist(), high.tolist(), strict=True))


def main() -> None:
    """Write `result.parquet`, one row per model, language, game (and all games) and token kind, then `meta.json`."""
    knobs = params()["reasoning_side"]
    started = time.monotonic()
    fetch(repo=knobs["repo"], commit=knobs["commit"], models=knobs["models"])
    out = step_dir(step="08-reasoning-side")
    (out / "result.parquet").unlink(missing_ok=True)
    eu = [lang.iso for lang in languages() if lang.eu]
    rng = np.random.default_rng(knobs["seed"])
    rows = []
    for model in knobs["models"]:
        data = {lang: episodes(lang=lang, model=model) for lang in eu}
        en = data["en"][0]
        for lang in eu:
            if lang == "en":
                continue
            eps, unusable = data[lang]
            keys = sorted(eps.keys() & en.keys())
            for game in ["all", *sorted({key[0] for key in keys})]:
                subset = keys if game == "all" else [key for key in keys if key[0] == game]
                found = ratio(lang=eps, en=en, keys=subset, rng=rng, draws=knobs["bootstrap_draws"])
                for kind, (point, low, high) in zip(KINDS, found, strict=True):
                    rows.append((model, lang, game, kind, len(subset), point, low, high, unusable))
    table = pl.DataFrame(
        rows,
        schema=["model", "lang", "game", "kind", "episodes", "ratio", "low", "high", "calls_without_usage"],
        orient="row",
    )
    write_json(
        path=out / "meta.json",
        payload={
            "measured": datetime.now(tz=UTC).date().isoformat(),
            "source": knobs["repo"],
            "commit": knobs["commit"],
            "models": knobs["models"],
            "rows": table.height,
            "automatic": "all quantities; nothing hand-scored",
            "runtime_s": round(time.monotonic() - started, 1),
            "hardware": "CPU only",
        },
    )
    buffer = io.BytesIO()
    table.write_parquet(buffer)
    write_atomic(path=out / "result.parquet", data=buffer.getvalue())
    print(table.filter(pl.col("game") == "all"))


if __name__ == "__main__":
    main()
