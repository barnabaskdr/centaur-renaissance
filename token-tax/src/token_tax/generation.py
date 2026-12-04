"""Vendor batch and OpenRouter calls for the output side, each answer reduced to one `Answer` row.

The three vendor batch APIs and OpenRouter return usage, stop reasons and reasoning in different shapes, and everything
past this module sees only `Answer`. A batch is submitted once, and its ID is what a re-run polls.
"""

import json
import os
from dataclasses import asdict, dataclass

import httpx

from token_tax.config import Model

KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google": "GEMINI_API_KEY"}
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
GEMINI = "https://generativelanguage.googleapis.com/v1beta"


@dataclass(frozen=True, slots=True)
class Job:
    custom_id: str
    prompt: str


@dataclass(frozen=True, slots=True)
class Answer:
    custom_id: str
    text: str
    input_tokens: int
    output_tokens: int  # everything billed as output, visible and hidden reasoning together
    reasoning_tokens: int  # 0 where the API gives no split, and step 06 then recounts with the open tokeniser
    reasoning_text: str  # trace or summary as returned, empty when unavailable
    ended: bool  # stopped on its own, not at the output limit
    trace_class: str  # full, summary or unavailable
    provider: str
    cost_usd: float | None  # billed cost where the API reports it, while vendor batches are priced from usage

    def row(self) -> dict:
        """Return the answer as a plain dict for JSONL."""
        return asdict(self)


def failed(custom_id: str, provider: str) -> Answer:
    """Return the row for a request the API reports as errored, which never counts towards a length."""
    return Answer(
        custom_id=custom_id,
        text="",
        input_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        reasoning_text="",
        ended=False,
        trace_class="unavailable",
        provider=f"{provider}:error",
        cost_usd=None,
    )


def _headers(vendor: str) -> dict[str, str]:
    key = os.environ[KEYS[vendor]]
    return {
        "anthropic": {"x-api-key": key, "anthropic-version": "2023-06-01"},
        "openai": {"authorization": f"Bearer {key}"},
        "google": {"x-goog-api-key": key},
    }[vendor]


def submit(client: httpx.Client, *, model: Model, jobs: list[Job], max_tokens: int) -> str:
    """Submit one vendor batch and return its ID, sending no temperature since the closed models reject or ignore it."""
    vendor = model.vendor or ""
    if vendor == "anthropic":
        requests = [
            {
                "custom_id": j.custom_id,
                "params": {
                    "model": model.api_id,
                    "max_tokens": max_tokens,
                    "thinking": {"type": "adaptive", "display": "summarized"},
                    "output_config": {"effort": model.effort},
                    "messages": [{"role": "user", "content": j.prompt}],
                },
            }
            for j in jobs
        ]
        response = client.post(
            "https://api.anthropic.com/v1/messages/batches", headers=_headers(vendor), json={"requests": requests}
        )
        response.raise_for_status()
        return response.json()["id"]
    if vendor == "openai":
        lines = "".join(
            json.dumps(
                {
                    "custom_id": j.custom_id,
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {
                        "model": model.api_id,
                        "input": j.prompt,
                        "max_output_tokens": max_tokens,
                        "reasoning": {"effort": model.effort, "summary": "auto"},
                    },
                }
            )
            + "\n"
            for j in jobs
        )
        upload = client.post(
            "https://api.openai.com/v1/files",
            headers=_headers(vendor),
            data={"purpose": "batch"},
            files={"file": ("batch.jsonl", lines.encode("utf-8"))},
        )
        upload.raise_for_status()
        response = client.post(
            "https://api.openai.com/v1/batches",
            headers=_headers(vendor),
            json={"input_file_id": upload.json()["id"], "endpoint": "/v1/responses", "completion_window": "24h"},
        )
        response.raise_for_status()
        return response.json()["id"]
    requests = [
        {
            "request": {
                "contents": [{"role": "user", "parts": [{"text": j.prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": max_tokens,
                    "thinkingConfig": {"thinkingLevel": str(model.effort).upper(), "includeThoughts": True},
                },
            },
            "metadata": {"key": j.custom_id},
        }
        for j in jobs
    ]
    response = client.post(
        f"{GEMINI}/models/{model.api_id}:batchGenerateContent",
        headers=_headers(vendor),
        json={"batch": {"display_name": jobs[0].custom_id, "input_config": {"requests": {"requests": requests}}}},
    )
    response.raise_for_status()
    return response.json()["name"]


def poll(client: httpx.Client, *, model: Model, batch_id: str) -> list[Answer] | None:
    """Return a finished batch's answers, or None while it is still running."""
    vendor = model.vendor or ""
    if vendor == "anthropic":
        status = client.get(f"https://api.anthropic.com/v1/messages/batches/{batch_id}", headers=_headers(vendor))
        status.raise_for_status()
        if status.json()["processing_status"] != "ended":
            return None
        results = client.get(status.json()["results_url"], headers=_headers(vendor))
        results.raise_for_status()
        return [parse_anthropic(json.loads(line)) for line in results.text.splitlines() if line.strip()]
    if vendor == "openai":
        status = client.get(f"https://api.openai.com/v1/batches/{batch_id}", headers=_headers(vendor))
        status.raise_for_status()
        body = status.json()
        if body["status"] not in ("completed", "failed", "expired", "cancelled"):
            return None
        if not body.get("output_file_id"):
            raise RuntimeError(f"OpenAI batch {batch_id} ended {body['status']} with no output")
        results = client.get(
            f"https://api.openai.com/v1/files/{body['output_file_id']}/content", headers=_headers(vendor)
        )
        results.raise_for_status()
        return [parse_openai(json.loads(line)) for line in results.text.splitlines() if line.strip()]
    status = client.get(f"{GEMINI}/{batch_id}", headers=_headers(vendor))
    status.raise_for_status()
    body = status.json()
    if not body.get("done"):
        return None
    inlined = body["response"]["inlinedResponses"]["inlinedResponses"]
    return [parse_gemini(item) for item in inlined]


def parse_anthropic(line: dict) -> Answer:
    """Reduce one Message Batches result line."""
    if line["result"]["type"] != "succeeded":
        return failed(custom_id=line["custom_id"], provider="anthropic")
    message = line["result"]["message"]
    text = "".join(block["text"] for block in message["content"] if block["type"] == "text")
    thinking = [block for block in message["content"] if block["type"] == "thinking"]
    return Answer(
        custom_id=line["custom_id"],
        text=text,
        input_tokens=message["usage"]["input_tokens"],
        output_tokens=message["usage"]["output_tokens"],
        reasoning_tokens=0,
        reasoning_text="\n".join(block.get("thinking", "") for block in thinking),
        ended=message["stop_reason"] != "max_tokens",
        trace_class="summary" if thinking else "unavailable",
        provider="anthropic",
        cost_usd=None,
    )


def parse_openai(line: dict) -> Answer:
    """Reduce one Batch API output line from the Responses endpoint."""
    if line.get("error") or line["response"]["status_code"] != 200:
        return failed(custom_id=line["custom_id"], provider="openai")
    body = line["response"]["body"]
    text = "".join(
        part["text"]
        for item in body["output"]
        if item["type"] == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    )
    summaries = [item for item in body["output"] if item["type"] == "reasoning" and item.get("summary")]
    usage = body["usage"]
    return Answer(
        custom_id=line["custom_id"],
        text=text,
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        reasoning_tokens=usage.get("output_tokens_details", {}).get("reasoning_tokens", 0),
        reasoning_text="\n".join(part.get("text", "") for item in summaries for part in item["summary"]),
        ended=body["status"] == "completed",
        trace_class="summary" if summaries else "unavailable",
        provider="openai",
        cost_usd=None,
    )


def parse_gemini(item: dict) -> Answer:
    """Reduce one inlined batch response, whose thought parts carry `thought: true` and are summaries."""
    if "response" not in item:
        return failed(custom_id=item["metadata"]["key"], provider="google")
    response = item["response"]
    candidate = response["candidates"][0]
    parts = candidate.get("content", {}).get("parts", [])
    usage = response["usageMetadata"]
    reasoning = usage.get("thoughtsTokenCount", 0)
    return Answer(
        custom_id=item["metadata"]["key"],
        text="".join(p.get("text", "") for p in parts if not p.get("thought")),
        input_tokens=usage["promptTokenCount"],
        output_tokens=usage.get("candidatesTokenCount", 0) + reasoning,
        reasoning_tokens=reasoning,
        reasoning_text="".join(p.get("text", "") for p in parts if p.get("thought")),
        ended=candidate["finishReason"] != "MAX_TOKENS",
        trace_class="summary" if any(p.get("thought") for p in parts) else "unavailable",
        provider="google",
        cost_usd=None,
    )


def openrouter(client: httpx.Client, *, model: Model, job: Job, max_tokens: int, temperature: float) -> Answer:
    """Run one job synchronously on OpenRouter's lowest-priced provider."""
    response = client.post(
        OPENROUTER,
        headers={"authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json={
            "model": model.api_id,
            "messages": [{"role": "user", "content": job.prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning": {"effort": model.effort},
            "provider": {"sort": "price"},
            "usage": {"include": True},
        },
    )
    response.raise_for_status()
    return parse_openrouter(custom_id=job.custom_id, body=response.json())


def parse_openrouter(custom_id: str, *, body: dict) -> Answer:
    """Reduce one chat completion, where a returned `reasoning` string is the full trace."""
    choice = body["choices"][0]
    usage = body["usage"]
    return Answer(
        custom_id=custom_id,
        text=choice["message"].get("content") or "",
        input_tokens=usage["prompt_tokens"],
        output_tokens=usage["completion_tokens"],
        reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
        reasoning_text=choice["message"].get("reasoning") or "",
        ended=choice["finish_reason"] != "length",
        trace_class="full" if choice["message"].get("reasoning") else "unavailable",
        provider=body.get("provider", ""),
        cost_usd=usage.get("cost"),
    )
