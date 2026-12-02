"""Generate answers to the output tasks in every language and record their billed output, under hard per-pool stops.

A wave is one run (the main run, the English-instruction test or an effort level) on one language and one model. Before it is sent, its worst case (UTF-8 bytes as an input-token bound plus the
full output limit, at the billed rate) is reserved in its pool's ledger. Waves go in drop order, so the last languages are
the ones a full budget leaves out. Batch IDs are saved the moment they exist, and a re-run polls them, never resubmits.
"""

import argparse
import hashlib
import io
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import httpx
import langid
import polars as pl
import yaml

from token_tax.budget import Ledger, Request, worst_case_usd
from token_tax.config import ROOT, Model, languages, models, params, prices
from token_tax.corpus import CORPUS
from token_tax.counters import BASELINE, Counter
from token_tax.generation import Answer, Job, openrouter, poll, submit
from token_tax.store import canonical_jsonl, step_dir, write_atomic, write_json
from token_tax.tokenisers import load

OUT = step_dir(step="06-output-side")
SUBMITTED = OUT / "submitted"
ANSWERS = OUT / "answers"
POLL_SECONDS = 300
OPENROUTER_WORKERS = 8
WAVE_WORKERS = 6  # waves advanced at once; one wave's 13 calls wait on its slowest answer
LEDGER_LOCK = threading.Lock()


def task_file() -> dict:
    """Return the tracked task file: English instructions and each language's rendering."""
    return yaml.safe_load((ROOT / "data" / "tasks.yaml").read_text(encoding="utf-8"))


@dataclass(frozen=True, slots=True)
class Wave:
    run: str
    lang: str
    model: Model
    jobs: list[Job]

    @property
    def name(self) -> str:
        """Return the file stem the wave's marker and answers are saved under."""
        return f"{self.run}--{self.lang}--{self.model.key}"


def english_tasks(tasks: dict) -> dict[str, str]:
    """Return every task's English instruction, article tasks first."""
    return {**tasks["tasks"], **tasks["act_tasks"]}


def rows(source: str, lang: str) -> list[dict]:
    """Return one language's units of one corpus source."""
    return [json.loads(line) for line in (CORPUS / source / f"{lang}.jsonl").open(encoding="utf-8")]


def short_acts() -> list[str]:
    """Return the EUR-Lex acts present in every output language whose English text is within `act_max_chars`."""
    limit = params()["axis1"]["act_max_chars"]
    ids = {r["unit_id"] for r in rows(source="eurlex", lang="en") if len(r["text"]) <= limit}
    for lang in languages():
        if lang.output_tasks:
            ids &= {r["unit_id"] for r in rows(source="eurlex", lang=lang.iso)}
    return sorted(ids)


def pick(tasks: list[str], ids: list[str], seed: int) -> dict[str, str]:
    """Assign each task a distinct document, lowest sha256(seed|task|doc_id) first."""
    chosen: dict[str, str] = {}
    for task in tasks:
        ranked = sorted(ids, key=lambda d: hashlib.sha256(f"{seed}|{task}|{d}".encode()).hexdigest())
        chosen[task] = next(d for d in ranked if d not in chosen.values())
    return chosen


def documents(tasks: dict, seed: int) -> dict[str, tuple[str, str]]:
    """Return each task's (source, doc_id): an NTREX article, or a short EUR-Lex act for an act task."""
    articles = sorted({r["doc_id"] for r in rows(source="ntrex", lang="en")})
    return {
        **{t: ("ntrex", d) for t, d in pick(tasks=list(tasks["tasks"]), ids=articles, seed=seed).items()},
        **{t: ("eurlex", d) for t, d in pick(tasks=list(tasks["act_tasks"]), ids=short_acts(), seed=seed).items()},
    }


def document_text(source: str, doc_id: str, lang: str) -> str:
    """Return one document in one language, an article's sentences in order or an act's whole text."""
    if source == "eurlex":
        return next(r["text"] for r in rows(source=source, lang=lang) if r["unit_id"] == doc_id)
    units = sorted((r for r in rows(source=source, lang=lang) if r["doc_id"] == doc_id), key=lambda r: r["unit_id"])
    return "\n".join(r["text"] for r in units)


def wave_order() -> list[str]:
    """Return English, Hungarian, then the other languages in reverse drop order."""
    drop = params()["axis1"]["language_drop_order"]
    wanted = {lang.iso for lang in languages() if lang.output_tasks}
    order = ["en", "hu", *reversed(drop)]
    missing = wanted - set(order)
    if missing:
        raise ValueError(f"language_drop_order leaves out {sorted(missing)}")
    return [iso for iso in order if iso in wanted]


def jobs_for(
    lang: str,
    tasks: dict,
    docs: dict[str, tuple[str, str]],
    dry_run: bool,
    english_instruction: bool = False,
    once: bool = False,
) -> list[Job]:
    """Build the wave's prompts, stopping the run on a language without every instruction unless it is a dry run."""
    english = english_tasks(tasks=tasks)
    if english_instruction:
        name = next(language.name for language in languages() if language.iso == lang)
        rendering = {task: f"{text} Answer in {name}." for task, text in english.items()}
    else:
        rendering = english if lang == "en" else tasks["instructions"].get(lang, {}).get("text", {})
    if set(rendering) != set(english) and not dry_run:
        raise ValueError(f"data/tasks.yaml has no complete instruction set for {lang}")
    repeats = params()["sampling"]["hungarian_repeats"] if lang == "hu" and not once else 1
    return [
        Job(
            custom_id=f"{lang}-{task}-{r}",
            prompt=f"{rendering.get(task, text)}\n\n{document_text(*docs[task], lang=lang)}",
        )
        for task, text in english.items()
        for r in range(1, repeats + 1)
    ]


def plan(tasks: dict, docs: dict[str, tuple[str, str]], dry_run: bool) -> list[Wave]:
    """Return the main waves, then the repeats and the English-instruction and effort tests, so a short budget drops those first."""
    axis = params()["axis1"]
    generation = [m for m in models() if m.generation]
    by_key = {m.key: m for m in generation}
    sweep = axis["effort_sweep"]
    return [
        *(
            Wave("main", lang, m, jobs_for(lang=lang, tasks=tasks, docs=docs, dry_run=dry_run))
            for lang in wave_order()
            for m in generation
        ),
        *(
            Wave(f"repeat-{r}", lang, m, jobs_for(lang=lang, tasks=tasks, docs=docs, dry_run=dry_run, once=True))
            for r in range(1, axis["repeat_runs"] + 1)
            for lang in wave_order()
            for m in generation
        ),
        *(
            Wave(
                "english-instruction",
                lang,
                m,
                jobs_for(lang=lang, tasks=tasks, docs=docs, dry_run=dry_run, english_instruction=True),
            )
            for lang in axis["english_instruction_languages"]
            for m in generation
        ),
        *(
            Wave(f"effort-{level}", lang, replace(by_key[key], effort=level), jobs_for(lang, tasks, docs, dry_run))
            for level in sweep["levels"]
            for lang in sweep["languages"]
            for key in sweep["models"]
        ),
    ]


def pool(model: Model) -> str:
    """Return the budget pool a model's spend counts against, its vendor's own cap if it has one, else `other`."""
    vendor = model.vendor or "other"
    return vendor if vendor in params()["axis1"]["budget_usd_caps"] else "other"


def worst_case(model: Model, jobs: list[Job]) -> float:
    """Return a wave's worst case, with UTF-8 bytes as the upper bound on input tokens for byte-level and SentencePiece BPE."""
    return worst_case_usd(
        requests=[Request(model=model.key, input_tokens=len(j.prompt.encode("utf-8"))) for j in jobs],
        prices=prices(),
        max_output_tokens=params()["sampling"]["max_output_tokens"],
    )


def billed(model: Model, answers: list[Answer]) -> float:
    """Return what a wave cost, the reported cost where there is one, otherwise usage at the batch rate."""
    rate = prices()[model.key]
    return sum(
        a.cost_usd
        if a.cost_usd is not None
        else (a.input_tokens * rate.input + a.output_tokens * rate.output) * rate.batch_multiplier / 1_000_000
        for a in answers
    )


def run_openrouter(client: httpx.Client, model: Model, jobs: list[Job], directory: Path) -> list[Answer]:
    """Run each job not yet answered, saving every answer as it arrives."""
    sampling = params()["sampling"]

    def one(job: Job) -> Answer:
        path = directory / f"{job.custom_id}.json"
        if path.exists():
            return Answer(**json.loads(path.read_text(encoding="utf-8")))
        answer = openrouter(
            client=client,
            model=model,
            job=job,
            max_tokens=sampling["max_output_tokens"],
            temperature=sampling["temperature"],
        )
        write_json(path=path, payload=answer.row())
        return answer

    with ThreadPoolExecutor(max_workers=OPENROUTER_WORKERS) as pool:
        return list(pool.map(one, jobs))


def check(answer: Answer, lang: str, model: str, count: Callable[[str], int] | None) -> dict:
    """Return the answer row with the completion check applied, splitting reasoning out where the API did not."""
    recount = count is not None and answer.reasoning_tokens == 0 and answer.trace_class != "unavailable"
    if recount and count is not None:
        visible = min(count(answer.text), answer.output_tokens)
        answer = replace(answer, reasoning_tokens=answer.output_tokens - visible)
    visible = answer.output_tokens - answer.reasoning_tokens
    detected = langid.classify(answer.text)[0] if answer.text else ""
    minimum = params()["axis1"]["min_answer_tokens"]
    return {
        **answer.row(),
        "model": model,
        "lang": lang,
        "detected_lang": detected,
        "visible_tokens": visible,
        "reasoning_split": "recounted" if recount else "api",
        "counts": answer.ended and detected == lang and visible >= minimum,
    }


def visible_counter(client: httpx.Client, model: Model) -> Callable[[str], int] | None:
    """Return a counter for the visible answer where the API bills reasoning without a separate count, else None."""
    if model.route == "openrouter":
        tokeniser = load(model=model)[1]
        return lambda text: len(tokeniser.encode(text, add_special_tokens=False))
    if model.vendor == "anthropic":
        rpm = params()["axis1"]["rate_limit_rpm"]["anthropic"]
        counter = Counter(client=client, model=model, rpm=rpm, cache=OUT / "count-cache" / model.key)
        return lambda text: counter.cached(text=text) - counter.cached(text=BASELINE)
    return None


def advance(client: httpx.Client, ledgers: dict[str, Ledger], wave: Wave) -> str:
    """Move one wave on and return done, waiting (still running), or unaffordable or refused (not submitted)."""
    model, jobs, name = wave.model, wave.jobs, wave.name
    result = ANSWERS / f"{name}.jsonl"
    if result.exists():
        return "done"
    sampling = params()["sampling"]
    marker = SUBMITTED / f"{name}.json"
    if not marker.exists():
        reserve = worst_case(model=model, jobs=jobs)
        with LEDGER_LOCK:
            reserved = ledgers[pool(model)].reserve(amount=reserve)
        if not reserved:
            return "unaffordable"
        batch_id = "openrouter"
        if model.route != "openrouter":
            try:
                batch_id = submit(
                    client=client,
                    model=model,
                    jobs=jobs,
                    max_tokens=sampling["max_output_tokens"],
                )
            except httpx.HTTPStatusError as err:
                with LEDGER_LOCK:
                    ledgers[pool(model)].settle(reserved=reserve, billed=0.0)
                print(f"⚠️ {name}: submit refused, {err.response.status_code} {err.response.text[:200]}")
                return "refused"
        write_json(
            path=marker,
            payload={"batch_id": batch_id, "reserved_usd": reserve, "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
        )
    state = json.loads(marker.read_text(encoding="utf-8"))
    if model.route == "openrouter":
        answers = run_openrouter(client=client, model=model, jobs=jobs, directory=OUT / "calls" / name)
    else:
        answers = poll(client=client, model=model, batch_id=state["batch_id"])
        if answers is None:
            return "waiting"
    count = visible_counter(client=client, model=model)
    checked = [
        {**check(answer=a, lang=wave.lang, model=model.key, count=count), "run": wave.run, "effort": model.effort}
        for a in answers
    ]
    write_atomic(path=result, data=canonical_jsonl(rows=checked, key=("custom_id",)))
    with LEDGER_LOCK:
        ledgers[pool(model)].settle(reserved=state["reserved_usd"], billed=billed(model=model, answers=answers))
    return "done"


def main() -> None:
    """Reserve, submit, poll and settle waves until every language is answered or the budget leaves the rest out."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print projected cost and send nothing")
    dry_run = parser.parse_args().dry_run
    seed = params()["corpus"]["seed"]
    tasks = task_file()
    docs = documents(tasks=tasks, seed=seed)
    waves = plan(tasks=tasks, docs=docs, dry_run=dry_run)
    if dry_run:
        expected = params()["axis1"]["expected_output_tokens"]
        caps = params()["axis1"]["budget_usd_caps"]
        print(f"{len(waves)} waves, {sum(len(w.jobs) for w in waves)} requests")
        for name, cap in caps.items():
            mine = [(w.model, w.jobs) for w in waves if pool(w.model) == name]
            total = sum(worst_case(model=m, jobs=jobs) for m, jobs in mine)
            typical = sum(
                billed(
                    model=m,
                    answers=[
                        Answer(
                            custom_id="",
                            text="",
                            input_tokens=len(j.prompt) // 3,
                            output_tokens=expected,
                            reasoning_tokens=0,
                            reasoning_text="",
                            ended=True,
                            trace_class="",
                            provider="",
                            cost_usd=None,
                        )
                        for j in jobs
                    ],
                )
                for m, jobs in mine
            )
            print(f"{name}: worst case ${total:.2f}, typical ${typical:.2f} at {expected} output tokens, cap ${cap}")
        return
    ledgers = {
        name: Ledger.open(path=OUT / f"ledger-{name}.json", cap_usd=cap)
        for name, cap in params()["axis1"]["budget_usd_caps"].items()
    }
    pending = list(waves)
    with httpx.Client(timeout=600) as client, ThreadPoolExecutor(max_workers=WAVE_WORKERS) as waves_pool:
        while pending:
            outcomes = waves_pool.map(lambda w: advance(client=client, ledgers=ledgers, wave=w), pending)
            states = {id(w): state for w, state in zip(pending, outcomes, strict=True)}
            pending = [w for w in pending if states[id(w)] != "done"]
            if "done" in states.values():
                continue
            if "waiting" not in states.values():
                break
            time.sleep(POLL_SECONDS)
    left_out = sorted({f"{w.run}/{w.lang}" for w in pending})
    write_json(
        path=OUT / "meta.json",
        payload={
            "finished_on": time.strftime("%Y-%m-%d"),
            "settled_usd": {name: ledger.settled_usd for name, ledger in ledgers.items()},
            "left_out_by_budget": left_out,
            "articles": docs,
        },
    )
    frames = [pl.read_ndjson(p) for p in sorted(ANSWERS.glob("*.jsonl"))]
    buffer = io.BytesIO()
    pl.concat(frames, how="diagonal_relaxed").write_parquet(buffer)
    write_atomic(path=OUT / "result.parquet", data=buffer.getvalue())
    spent = ", ".join(f"{name} ${ledger.settled_usd:.2f}" for name, ledger in ledgers.items())
    print(f"✅ settled {spent}, left out by budget: {', '.join(left_out) or 'none'}")


if __name__ == "__main__":
    main()
