"""Putin census pilot under the rule frozen in probe.md: a seeded per-quarter sample of en.kremlin.ru English
transcripts from out/putin_index.jsonl, coded by Claude under the strict codebook, then the frozen variation and
trend lines and the length-controlled level against Orbán. Arguments: sample|code|score; code takes a cap"""

import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hijacked_victimhood.census.orban_pilot import MIN_CHARS, SEED, _quarter
from hijacked_victimhood.census.trump_held import _logit
from hijacked_victimhood.coding.code_llm import _claude_speech
from hijacked_victimhood.sources.fetch_anchor import _text
from hijacked_victimhood.sources.orban_english_frame import _get

INDEX, SAMPLE = Path("out/putin_index.jsonl"), Path("out/putin_sample.jsonl")
LABELS = Path("out/putin_strict_claude.jsonl")
# the live site stopped answering on 2026-11-19; Wayback redirects a partial timestamp to the nearest capture
PAGE = "https://web.archive.org/web/2026id_/http://en.kremlin.ru/events/president/transcripts/"
PER_QUARTER, FIRST = 5, "2018-01-01"
FOOTER = (
    "Creative Commons",
    "All content on this site",
    "Published in sections",
    "Official Website of the President",
    "en.kremlin.ru",
)


def _speech(slug: str) -> str:
    return "\n\n".join(p for p in _text(_get(PAGE + slug)).split("\n\n") if not any(f in p for f in FOOTER))


def sample() -> None:
    """Walk each quarter's speeches in seeded order, fetching until five reach the length floor."""
    rng = random.Random(SEED)
    index = [r for r in map(json.loads, INDEX.read_text().splitlines()) if r["date"] >= FIRST]
    picked = []
    for q in sorted({_quarter(r["date"]) for r in index}):
        inq = sorted((r for r in index if _quarter(r["date"]) == q), key=lambda r: r["slug"])
        rng.shuffle(inq)
        got = []
        for r in inq:
            text = _speech(r["slug"])
            if len(text) >= MIN_CHARS:
                got.append({**r, "chars": len(text), "text": text})
            if len(got) == PER_QUARTER:
                break
        print(f"{q}: {len(got)}", file=sys.stderr)
        picked += got
    SAMPLE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked))
    print(f"✅ {len(picked)} speeches", file=sys.stderr)


def code() -> None:
    """Code the sample with Claude under the strict codebook, resuming from earlier labels."""
    done = {json.loads(line)["slug"] for line in LABELS.read_text().splitlines()} if LABELS.exists() else set()
    todo = [r for r in map(json.loads, SAMPLE.read_text().splitlines()) if r["slug"] not in done]
    todo = todo[: int(sys.argv[2])] if len(sys.argv) > 2 else todo
    with ThreadPoolExecutor(max_workers=8) as ex, LABELS.open("a") as f:
        for r, lab in zip(
            todo, ex.map(lambda r: _claude_speech("Putin", text=r["text"], variant="strict"), todo), strict=True
        ):
            f.write(json.dumps({"slug": r["slug"], **lab}) + "\n")
            f.flush()
    print(f"✅ {len(done) + len(todo)} coded of {len(SAMPLE.read_text().splitlines())}", file=sys.stderr)


def score() -> None:
    """Print coverage, HV by half-year, the frozen variation and trend lines, and the level against Orbán."""
    rows = list(map(json.loads, SAMPLE.read_text().splitlines()))
    lab = {j["slug"]: j["hv"] for j in map(json.loads, LABELS.read_text().splitlines())}
    rows = [r for r in rows if r["slug"] in lab]
    print(f"coded {len(rows)}/{len(SAMPLE.read_text().splitlines())}")
    for h in sorted({f"{r['date'][:4]}H{1 + (int(r['date'][5:7]) > 6)}" for r in rows}):
        ys = [lab[r["slug"]] for r in rows if f"{r['date'][:4]}H{1 + (int(r['date'][5:7]) > 6)}" == h]
        print(f"  {h}: HV {sum(ys)}/{len(ys)}")
    t = [(int(r["date"][:4]) + (int(r["date"][5:7]) - 0.5) / 12, lab[r["slug"]]) for r in rows]
    share, xm = sum(y for _, y in t) / len(t), sum(x for x, _ in t) / len(t)
    sxx = sum((x - xm) ** 2 for x, _ in t)
    slope, se = sum((x - xm) * y for x, y in t) / sxx, math.sqrt(share * (1 - share) / sxx)
    print(f"HV share {share:.2f} (variation line 0.10-0.90: {0.1 <= share <= 0.9}); "
          f"linear trend {slope:+.3f}/yr (95% {slope - 1.96 * se:+.3f} to {slope + 1.96 * se:+.3f})")  # fmt: skip
    orb = {r["slug"]: r for r in map(json.loads, Path("out/held_sample.jsonl").read_text().splitlines())}
    olab = {j["slug"]: j["hv"] for j in map(json.loads, Path("out/held_strict_claude.jsonl").read_text().splitlines())}
    keep = [s for s in orb if s in olab]
    y = np.array([lab[r["slug"]] for r in rows] + [olab[s] for s in keep], dtype=float)
    who = np.array([1.0] * len(rows) + [0.0] * len(keep))
    ln = np.log([r["chars"] for r in rows] + [orb[s]["chars"] for s in keep])
    b, se2 = _logit(np.column_stack([np.ones_like(y), who, ln]), y=y)
    lo, hi = b[1] - 1.96 * se2[1], b[1] + 1.96 * se2[1]
    print(f"Putin against Orbán, length held fixed: odds ratio {math.exp(b[1]):.2f} "
          f"(95% {math.exp(lo):.2f}-{math.exp(hi):.2f}); levels differ: {lo > 0 or hi < 0}")  # fmt: skip


if __name__ == "__main__":
    {"sample": sample, "code": code, "score": score}[sys.argv[1]]()
