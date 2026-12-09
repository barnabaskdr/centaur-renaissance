"""Trump census pilot under the rule frozen in probe.md: a seeded per-quarter sample of APP spoken remarks from
out/trump_index.jsonl, coded by Claude under the strict codebook, then the frozen level and term tests against the
Orbán pilot. Arguments: sample|code|score; code takes an optional cap on new labels"""

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hijacked_victimhood.census.orban_pilot import MIN_CHARS, SEED, _quarter
from hijacked_victimhood.checks.hu_speech import _rr
from hijacked_victimhood.coding.code_llm import _claude_speech
from hijacked_victimhood.sources.fetch_anchor import APP, _text
from hijacked_victimhood.sources.orban_english_frame import _get

INDEX, SAMPLE = Path("out/trump_index.jsonl"), Path("out/trump_sample.jsonl")
LABELS = Path("out/trump_strict_claude.jsonl")
PER_QUARTER, TERM2 = 5, "2025-01-20"


def sample() -> None:
    """Walk each quarter's documents in seeded order, fetching until five reach the length floor."""
    rng = random.Random(SEED)
    index = [json.loads(line) for line in INDEX.read_text().splitlines()]
    picked = []
    for q in sorted({_quarter(r["date"]) for r in index}):
        inq = sorted((r for r in index if _quarter(r["date"]) == q), key=lambda r: r["slug"])
        rng.shuffle(inq)
        got = []
        for r in inq:
            text = _text(_get(APP + r["slug"]))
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
            todo, ex.map(lambda r: _claude_speech("Trump", text=r["text"], variant="strict"), todo), strict=True
        ):
            f.write(json.dumps({"slug": r["slug"], **lab}) + "\n")
            f.flush()
    print(f"✅ {len(done) + len(todo)} coded of {len(SAMPLE.read_text().splitlines())}", file=sys.stderr)


def score() -> None:
    """Print coverage, the HV share by half-year, and the frozen variation, level and term lines."""
    rows = {r["slug"]: r for r in map(json.loads, SAMPLE.read_text().splitlines())}
    lab = {j["slug"]: j["hv"] for j in map(json.loads, LABELS.read_text().splitlines())}
    orban = [j["hv"] for j in map(json.loads, Path("out/pilot_strict_claude.jsonl").read_text().splitlines())]
    print(f"coded {len(lab)}/{len(rows)}")
    for h in sorted({f"{r['date'][:4]}H{1 + (int(r['date'][5:7]) > 6)}" for r in rows.values()}):
        ys = [lab[s] for s, r in rows.items() if s in lab and f"{r['date'][:4]}H{1 + (int(r['date'][5:7]) > 6)}" == h]
        print(f"  {h}: HV {sum(ys)}/{len(ys)}")
    ys = [lab[s] for s in rows if s in lab]
    share = sum(ys) / len(ys)
    print(f"Trump HV share {share:.2f} (variation line 0.10-0.90: {0.1 <= share <= 0.9})")
    r, lo, hi = _rr(sum(ys), na=len(ys), b=sum(orban), nb=len(orban))
    print(f"Trump/Orbán HV share {r:.2f} (95% {lo:.2f}-{hi:.2f}); levels differ: {lo > 1 or hi < 1}")
    t2 = [lab[s] for s, row in rows.items() if s in lab and row["date"] >= TERM2]
    t1 = [lab[s] for s, row in rows.items() if s in lab and row["date"] < TERM2]
    r, lo, hi = _rr(sum(t2), na=len(t2), b=sum(t1), nb=len(t1))
    print(f"second/first term HV share {r:.2f} (95% {lo:.2f}-{hi:.2f}); {sum(t1)}/{len(t1)} then {sum(t2)}/{len(t2)}")
    print(f"HV rises in the second term (interval above 1): {lo > 1}")


if __name__ == "__main__":
    {"sample": sample, "code": code, "score": score}[sys.argv[1]]()
