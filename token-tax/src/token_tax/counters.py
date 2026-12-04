"""Each closed vendor's own token-counting endpoint, rate-limited, retried and cached on disk by text hash.

Step 03 counts the corpus with it, and step 06 counts Claude's visible answers, since Anthropic bills thinking inside
`output_tokens` without a separate count.
"""

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from token_tax.config import Model
from token_tax.store import write_json

KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google": "GEMINI_API_KEY"}
BASELINE = "."


class Counter:
    """One vendor's counting endpoint behind a fixed request interval, a retry on 429 and 5xx, and a disk cache."""

    def __init__(self, client: httpx.Client, *, model: Model, rpm: int, cache: Path) -> None:
        self.client = client
        self.cache = cache
        self.model = model
        self.interval = 60 / rpm
        self.last = 0.0
        self.request = REQUESTS[model.vendor or ""]

    def cached(self, text: str) -> int:
        """Return the count from the cache, asking the vendor only for text not seen before."""
        path = self.cache / f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["tokens"]
        tokens = self.count(text=text)
        write_json(path=path, payload={"tokens": tokens})
        return tokens

    def count(self, text: str) -> int:
        """Return the vendor's input-token count for one user message holding `text`."""
        for attempt in range(6):
            wait = self.last + self.interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            response = self.request(self.client, self.model.api_id or "", text)
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(float(response.headers.get("retry-after", 2**attempt)))
                continue
            response.raise_for_status()
            return PARSE[self.model.vendor or ""](response.json())
        raise RuntimeError(f"{self.model.key}: counter kept refusing")


def _anthropic(client: httpx.Client, model_id: str, text: str) -> httpx.Response:
    return client.post(
        "https://api.anthropic.com/v1/messages/count_tokens",
        headers={"x-api-key": os.environ[KEYS["anthropic"]], "anthropic-version": "2023-06-01"},
        json={"model": model_id, "messages": [{"role": "user", "content": text}]},
    )


def _openai(client: httpx.Client, model_id: str, text: str) -> httpx.Response:
    return client.post(
        "https://api.openai.com/v1/responses/input_tokens",
        headers={"authorization": f"Bearer {os.environ[KEYS['openai']]}"},
        json={"model": model_id, "input": text},
    )


def _google(client: httpx.Client, model_id: str, text: str) -> httpx.Response:
    return client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:countTokens",
        headers={"x-goog-api-key": os.environ[KEYS["google"]]},
        json={"contents": [{"role": "user", "parts": [{"text": text}]}]},
    )


REQUESTS: dict[str, Callable[[httpx.Client, str, str], httpx.Response]] = {
    "anthropic": _anthropic,
    "openai": _openai,
    "google": _google,
}
PARSE: dict[str, Callable[[dict], int]] = {
    "anthropic": lambda body: body["input_tokens"],
    "openai": lambda body: body["input_tokens"],
    "google": lambda body: body["totalTokens"],
}
