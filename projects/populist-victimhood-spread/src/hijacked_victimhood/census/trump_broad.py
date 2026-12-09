"""Trump broad census under the rule frozen in probe.md: the pilot and held-out Trump speeches recoded by Claude under
the broad codebook beside their strict labels, so all four leaders have a broad share.
Arguments: code|score"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hijacked_victimhood.checks.victimiser import _wilson
from hijacked_victimhood.coding.code_llm import _claude_speech

SETS = (("trump_sample", "trump_strict_claude"), ("trump_held_sample", "trump_held_strict_claude"))
OUT = Path("out/trump_broad_claude.jsonl")


def _rows() -> list[dict]:
    return [json.loads(line) for s, _ in SETS for line in Path(f"out/{s}.jsonl").read_text().splitlines()]


def code() -> None:
    """Code every Trump speech under the broad codebook, resuming from earlier labels."""
    done = {json.loads(line)["slug"] for line in OUT.read_text().splitlines()} if OUT.exists() else set()
    todo = [r for r in _rows() if r["slug"] not in done]
    with ThreadPoolExecutor(max_workers=8) as ex, OUT.open("a") as f:
        for r, lab in zip(
            todo, ex.map(lambda r: _claude_speech("Trump", text=r["text"], variant="broad"), todo), strict=True
        ):
            f.write(json.dumps({"slug": r["slug"], **lab}) + "\n")
            f.flush()
    print(f"✅ {len(done) + len(todo)} broad labels", file=sys.stderr)


def score() -> None:
    """Print the broad and strict shares and how often strict HV is also broad HV."""
    broad = {j["slug"]: j["hv"] for j in map(json.loads, OUT.read_text().splitlines())}
    strict = {
        j["slug"]: j["hv"] for _, s in SETS for j in map(json.loads, Path(f"out/{s}.jsonl").read_text().splitlines())
    }
    slugs = [r["slug"] for r in _rows() if r["slug"] in strict]
    n, k, ks = len(slugs), sum(broad[s] for s in slugs), sum(strict[s] for s in slugs)
    both = sum(broad[s] and strict[s] for s in slugs)
    lo, hi = _wilson(k, n=n)
    print(f"Trump: broad HV {k}/{n} = {k / n:.2f} (95% {lo:.2f}-{hi:.2f}); strict {ks}/{n} = {ks / n:.2f}")
    print(f"strict HV also broad HV: {both}/{ks}")


if __name__ == "__main__":
    {"code": code, "score": score}[sys.argv[1]]()
