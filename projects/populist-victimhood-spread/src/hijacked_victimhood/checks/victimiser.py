"""Victimiser-type check under the rule frozen in probe.md: the Erdoğan and Putin pilot samples recoded by Claude under
the broad codebook, which also counts foreign powers and institutions as victimisers, beside their strict labels.
Arguments: code|score"""

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hijacked_victimhood.coding.code_llm import _claude_speech

LEADERS = {"Erdoğan": "erdogan", "Putin": "putin"}
ERDOGAN_LINE = 0.30


def _rows(key: str) -> list[dict]:
    return [json.loads(line) for line in Path(f"out/{key}_sample.jsonl").read_text().splitlines()]


def code() -> None:
    """Code both samples under the broad codebook, resuming from earlier labels."""
    for leader, key in LEADERS.items():
        path = Path(f"out/{key}_broad_claude.jsonl")
        done = {json.loads(line)["slug"] for line in path.read_text().splitlines()} if path.exists() else set()
        todo = [r for r in _rows(key) if r["slug"] not in done]
        with ThreadPoolExecutor(max_workers=8) as ex, path.open("a") as f:
            for r, lab in zip(
                todo,
                ex.map(
                    lambda r: _claude_speech(leader, text=r["text"], variant="broad"),  # noqa: B023 - run in loop
                    todo,
                ),
                strict=True,
            ):
                f.write(json.dumps({"slug": r["slug"], **lab}) + "\n")
                f.flush()
        print(f"✅ {leader}: {len(done) + len(todo)} broad labels", file=sys.stderr)


def _wilson(k: int, *, n: int) -> tuple[float, float]:
    p, z = k / n, 1.96
    mid, half = (
        (p + z * z / (2 * n)) / (1 + z * z / n),
        z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n),
    )
    return mid - half, mid + half


def score() -> None:
    """Print the broad and strict HV shares per leader and the frozen Erdoğan line."""
    for leader, key in LEADERS.items():
        slugs = {r["slug"] for r in _rows(key)}
        broad = {
            j["slug"]: j["hv"] for j in map(json.loads, Path(f"out/{key}_broad_claude.jsonl").read_text().splitlines())
        }
        strict = {
            j["slug"]: j["hv"] for j in map(json.loads, Path(f"out/{key}_strict_claude.jsonl").read_text().splitlines())
        }
        n, k, ks = len(slugs), sum(broad[s] for s in slugs), sum(strict[s] for s in slugs)
        lo, hi = _wilson(k, n=n)
        print(f"{leader}: broad HV {k}/{n} = {k / n:.2f} (95% {lo:.2f}-{hi:.2f}); strict {ks}/{n}")
        if leader == "Erdoğan":
            print(f"Erdoğan broad share at least {ERDOGAN_LINE}: {k / n >= ERDOGAN_LINE}")


if __name__ == "__main__":
    {"code": code, "score": score}[sys.argv[1]]()
