"""Guard the steps' sampling, counting, joining, reasoning parsing and batch spending."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import cast

import httpx
import polars as pl
import pytest
from transformers import PreTrainedTokenizerBase

from token_tax.budget import Ledger
from token_tax.config import models
from token_tax.generation import Answer, Job, parse_anthropic, parse_gemini, parse_openai, parse_openrouter

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step: str) -> ModuleType:
    """Import a step's run.py as a module."""
    spec = importlib.util.spec_from_file_location(step.replace("-", "_"), STEPS / step / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TMX = """<?xml version="1.0" encoding="UTF-16LE"?>
<tmx version="1.4"><header srclang="EN-GB"/><body>
<tu><tuv xml:lang="EN-GB"><seg>Article 1</seg></tuv><tuv xml:lang="HU-HU"><seg>1. cikk</seg></tuv></tu>
<tu><tuv xml:lang="EN-GB"><seg>Done at Brussels.</seg></tuv><tuv xml:lang="GA-IE"><seg> </seg></tuv></tu>
</body></tmx>"""


def test_tmx_units_number_units_and_drop_empty_segments() -> None:
    corpus = load(step="01-corpus")
    units = list(corpus._tmx_units(data=TMX.encode("utf-16-le"), celex="32024R0001"))
    assert units == [
        ("32024R0001:00001", {"EN": "Article 1", "HU": "1. cikk"}),
        ("32024R0001:00002", {"EN": "Done at Brussels."}),
    ]


def test_selection_key_ignores_language_and_inversion_is_its_own_inverse() -> None:
    corpus = load(step="01-corpus")
    key = corpus._key(seed=1, source="dgt", unit_id="32024R0001:00001")
    assert corpus._invert(key=corpus._invert(key=key)) == key
    assert corpus._invert(key="0") > corpus._invert(key="1")


def test_xhtml_text_keeps_paragraphs_and_collapses_whitespace(tmp_path: Path) -> None:
    corpus = load(step="01-corpus")
    path = tmp_path / "act.xhtml"
    path.write_text(
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>A  <span>b</span>\n c</p><p> </p><p>D</p></body></html>',
        encoding="utf-8",
    )
    assert corpus._xhtml_text(path=path) == "A b c\nD"


def test_chunks_respect_the_limit_and_keep_order() -> None:
    count = load(step="03-closed-count")
    texts = {"a": "x" * 6, "b": "x" * 6, "c": "x" * 30}
    assert count.chunks(units=["a", "b", "c"], texts=texts, limit=14) == [["a", "b"], ["c"]]


def test_counter_retries_429_and_caches(tmp_path: Path, *, monkeypatch: pytest.MonkeyPatch) -> None:
    count = load(step="03-closed-count")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    replies = iter([httpx.Response(429, headers={"retry-after": "0"}), httpx.Response(200, json={"input_tokens": 9})])
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return next(replies)

    model = next(m for m in models() if m.vendor == "anthropic")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        counter = count.Counter(client=client, model=model, rpm=60_000, cache=tmp_path)
        assert counter.cached(text="szia") == 9
        assert counter.cached(text="szia") == 9
    assert len(calls) == 2


def test_racka_reduction_uses_units_both_tokenisers_counted() -> None:
    validate = load(step="04-validate")
    counts = pl.DataFrame(
        {
            "model": ["racka-4b", "qwen3-4b", "racka-4b", "qwen3-4b", "qwen3-4b"],
            "lang": ["hu"] * 5,
            "source": ["ntrex"] * 5,
            "unit_id": ["a", "a", "b", "b", "c"],
            "tokens": [5, 10, 5, 10, 99],
        }
    )
    row = validate.racka_reduction(counts=counts).to_dicts()[0]
    assert row["units"] == 2 and row["reduction"] == 0.5


def test_ratios_join_on_shared_units_only() -> None:
    derive = load(step="05-derive")
    table = pl.DataFrame(
        {
            "model": ["m"] * 4,
            "source": ["dgt"] * 4,
            "lang": ["en", "en", "hu", "hu"],
            "unit": ["1", "2", "1", "3"],
            "doc_id": ["d"] * 4,
            "tokens": [10, 10, 15, 100],
        }
    )
    hu = derive.ratios(table=table).filter(pl.col("lang") == "hu").to_dicts()[0]
    assert hu["ratio"] == 1.5 and hu["units"] == 1 and hu["ratio_all_shared"] == 1.5


def test_parsers_split_reasoning_from_visible_output() -> None:
    anthropic = parse_anthropic(
        {
            "custom_id": "hu-summary-1",
            "result": {
                "type": "succeeded",
                "message": {
                    "content": [{"type": "text", "text": "Szia"}],
                    "usage": {"input_tokens": 3, "output_tokens": 4},
                    "stop_reason": "end_turn",
                },
            },
        }
    )
    assert anthropic.ended and anthropic.trace_class == "unavailable"
    openai = parse_openai(
        {
            "custom_id": "x",
            "response": {
                "status_code": 200,
                "body": {
                    "status": "incomplete",
                    "output": [
                        {"type": "reasoning", "summary": [{"text": "…"}]},
                        {"type": "message", "content": [{"type": "output_text", "text": "Hi"}]},
                    ],
                    "usage": {
                        "input_tokens": 3,
                        "output_tokens": 50,
                        "output_tokens_details": {"reasoning_tokens": 40},
                    },
                },
            },
        }
    )
    assert (openai.text, openai.reasoning_tokens, openai.ended, openai.trace_class) == ("Hi", 40, False, "summary")
    gemini = parse_gemini(
        {
            "metadata": {"key": "x"},
            "response": {
                "candidates": [
                    {"content": {"parts": [{"text": "t", "thought": True}, {"text": "Hi"}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "thoughtsTokenCount": 30},
            },
        }
    )
    assert (gemini.text, gemini.output_tokens, gemini.trace_class) == ("Hi", 32, "summary")
    routed = parse_openrouter(
        custom_id="x",
        body={
            "provider": "DeepInfra",
            "choices": [{"message": {"content": "Hi", "reasoning": "r"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 8000, "cost": 0.001},
        },
    )
    assert (routed.ended, routed.trace_class, routed.cost_usd) == (False, "full", 0.001)


def test_a_rerun_polls_a_submitted_batch_instead_of_resubmitting(
    tmp_path: Path, *, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = load(step="06-output-side")
    monkeypatch.setattr(output, "SUBMITTED", tmp_path / "submitted")
    monkeypatch.setattr(output, "ANSWERS", tmp_path / "answers")
    model = next(m for m in models() if m.generation and m.route == "vendor_batch")
    jobs = [Job(custom_id="en-summary-1", prompt="Summarise.")]
    ledger = Ledger.open(path=tmp_path / "ledger.json", cap_usd=20.0)
    assert ledger.reserve(amount=1.0)
    (tmp_path / "submitted").mkdir()
    (tmp_path / "submitted" / f"main--en--{model.key}.json").write_text(
        json.dumps({"batch_id": "b1", "reserved_usd": 1.0})
    )

    def no_submit(**_: object) -> str:
        raise AssertionError("submitted twice")

    answer = Answer(
        custom_id="en-summary-1",
        text="The article says the weather will be warm and dry across the country for the rest of the week.",
        input_tokens=10,
        output_tokens=30,
        reasoning_tokens=0,
        reasoning_text="",
        ended=True,
        trace_class="unavailable",
        provider="test",
        cost_usd=None,
    )
    monkeypatch.setattr(output, "submit", no_submit)
    monkeypatch.setattr(output, "poll", lambda **_: [answer])
    with httpx.Client() as client:
        state = output.advance(
            client=client, ledgers={output.pool(model): ledger}, wave=output.Wave("main", "en", model, jobs)
        )
    assert state == "done"
    assert ledger.reserved_usd == 0.0 and 0 < ledger.settled_usd < 0.01
    row = json.loads((tmp_path / "answers" / f"main--en--{model.key}.jsonl").read_text())
    assert row["counts"] and row["detected_lang"] == "en"


def test_a_wave_is_never_submitted_past_its_own_pools_cap(tmp_path: Path, *, monkeypatch: pytest.MonkeyPatch) -> None:
    output = load(step="06-output-side")
    monkeypatch.setattr(output, "SUBMITTED", tmp_path / "submitted")
    monkeypatch.setattr(output, "ANSWERS", tmp_path / "answers")
    monkeypatch.setattr(output, "submit", lambda **_: (_ for _ in ()).throw(AssertionError("submitted")))
    model = next(m for m in models() if m.generation and m.vendor == "anthropic")
    ledgers = {
        "anthropic": Ledger.open(path=tmp_path / "anthropic.json", cap_usd=0.0001),
        "other": Ledger.open(path=tmp_path / "other.json", cap_usd=1000.0),
    }
    with httpx.Client() as client:
        state = output.advance(
            client=client, ledgers=ledgers, wave=output.Wave("main", "en", model, [Job(custom_id="a", prompt="x")])
        )
    assert state == "unaffordable"
    assert not (tmp_path / "submitted").exists()


class WordTokeniser:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[str]:
        """Split text on whitespace, standing in for a tokenizer."""
        return text.split()


def test_recorded_openrouter_answer_gets_its_reasoning_recounted() -> None:
    output = load(step="06-output-side")
    body = json.loads((Path(__file__).parent / "fixtures" / "openrouter.json").read_text(encoding="utf-8"))
    answer = parse_openrouter(custom_id="en-summary-1", body=body)
    assert answer.trace_class == "full" and answer.reasoning_tokens == 0 and answer.reasoning_text
    tokeniser = cast(PreTrainedTokenizerBase, WordTokeniser())
    row = output.check(
        answer=answer,
        lang="en",
        model="gpt-oss-120b",
        count=lambda text: len(tokeniser.encode(text, add_special_tokens=False)),
    )
    assert row["reasoning_split"] == "recounted"
    assert row["visible_tokens"] == len(answer.text.split())
    assert row["reasoning_tokens"] == answer.output_tokens - row["visible_tokens"]
