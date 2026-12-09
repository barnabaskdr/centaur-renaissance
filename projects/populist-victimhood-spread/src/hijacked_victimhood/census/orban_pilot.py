"""Pilot census of Orbán's hijacked victimhood, 2019 Q3 to 2025 Q4, under the rule frozen in probe.md: a seeded
sample of frame pages per quarter, coded by Claude under the strict codebook, then the frozen trend and borrowing
tests; the held set is every other pool page, the frozen held-out replication. Arguments: sample|code|score
[pilot|held] (default pilot); code takes an optional cap on new labels, to keep each run short."""

import json
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hijacked_victimhood.coding.code_llm import _claude_speech
from hijacked_victimhood.sources.fetch_anchor import ANNEX

FRAME = Path("out/frame.jsonl")
SET = sys.argv[2] if len(sys.argv) > 2 else "pilot"
SAMPLE = Path(f"out/{SET}_sample.jsonl")
LABELS = Path(f"out/{SET}_strict_claude.jsonl")
SEED, PER_QUARTER, MIN_CHARS = 20261119, 5, 1500
FIRST, LAST = "2019-07-01", "2025-12-31"
CPAC_HU = "2022-05-19"  # first CPAC Hungary, the split for the borrowing test
# US-movement frames; counted per 1,000 words in Orbán's text, never fed to the coder
US_FRAMES = (
    r"weaponi[sz]|deep state|\bwoke\b|cancel culture|\bMAGA\b|make america great|drain(?:ing)? the swamp|\bCPAC\b"
)


def _quarter(date: str) -> str:
    return f"{date[:4]}Q{(int(date[5:7]) - 1) // 3 + 1}"


def sample() -> None:
    """Draw the seeded per-quarter sample from the dated frame, leaving out the annex speeches."""
    annex = {url.rpartition("/")[2] for url, _ in ANNEX.values()}
    rows = [json.loads(line) for line in FRAME.read_text().splitlines()]
    pool = sorted(
        (r for r in rows if FIRST <= r["date"] <= LAST and r["chars"] >= MIN_CHARS and r["slug"] not in annex),
        key=lambda r: r["slug"],
    )
    if SET == "held":
        pilot = {json.loads(line)["slug"] for line in Path("out/pilot_sample.jsonl").read_text().splitlines()}
        held = [r for r in pool if r["slug"] not in pilot]
        SAMPLE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held))
        print(f"✅ {len(held)} held-out speeches", file=sys.stderr)
        return
    rng = random.Random(SEED)
    picked = []
    for q in sorted({_quarter(r["date"]) for r in pool}):
        inq = [r for r in pool if _quarter(r["date"]) == q]
        if len(inq) < PER_QUARTER:
            print(f"⚠️ {q}: only {len(inq)} in the frame, all taken", file=sys.stderr)
        picked += rng.sample(inq, min(PER_QUARTER, len(inq)))
    SAMPLE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked))
    print(f"✅ {len(picked)} speeches", file=sys.stderr)


def code() -> None:
    """Code the sample with Claude under the strict codebook, resuming from earlier labels."""
    done = {json.loads(line)["slug"] for line in LABELS.read_text().splitlines()} if LABELS.exists() else set()
    todo = [r for r in map(json.loads, SAMPLE.read_text().splitlines()) if r["slug"] not in done]
    todo = todo[: int(sys.argv[3])] if len(sys.argv) > 3 else todo
    with ThreadPoolExecutor(max_workers=8) as ex, LABELS.open("a") as f:
        for r, lab in zip(
            todo, ex.map(lambda r: _claude_speech("Orbán", text=r["text"], variant="strict"), todo), strict=True
        ):
            f.write(json.dumps({"slug": r["slug"], **lab}) + "\n")
            f.flush()
    print(f"✅ {len(done) + len(todo)} coded of {len(SAMPLE.read_text().splitlines())}", file=sys.stderr)


def _ratio_ci(a: float, *, na: float, b: float, nb: float) -> tuple[float, float, float]:
    # log rate ratio with the usual 1/a + 1/b variance; a 0.5 continuity add keeps empty cells finite
    a, b = a + 0.5, b + 0.5
    r, se = (a / na) / (b / nb), math.sqrt(1 / a + 1 / b)
    return r, r * math.exp(-1.96 * se), r * math.exp(1.96 * se)


def score() -> None:
    """Print coverage, the HV share by half-year, and the frozen trend and borrowing tests."""
    rows = {r["slug"]: r for r in map(json.loads, SAMPLE.read_text().splitlines())}
    lab = {j["slug"]: j for j in map(json.loads, LABELS.read_text().splitlines())}
    print(f"coded {len(lab)}/{len(rows)}")
    t = [(int(r["date"][:4]) + (int(r["date"][5:7]) - 0.5) / 12, lab[s]["hv"]) for s, r in rows.items() if s in lab]
    for h in sorted({f"{r['date'][:4]}H{1 + (int(r['date'][5:7]) > 6)}" for r in rows.values()}):
        ys = [
            lab[s]["hv"]
            for s, r in rows.items()
            if s in lab and f"{r['date'][:4]}H{1 + (int(r['date'][5:7]) > 6)}" == h
        ]
        print(f"  {h}: HV {sum(ys)}/{len(ys)}")
    share = sum(y for _, y in t) / len(t)
    xm = sum(x for x, _ in t) / len(t)
    slope = sum((x - xm) * y for x, y in t) / sum((x - xm) ** 2 for x, _ in t)
    se = math.sqrt(share * (1 - share) / sum((x - xm) ** 2 for x, _ in t))
    print(f"HV share {share:.2f} (variation line 0.10-0.90: {0.1 <= share <= 0.9}); "
          f"linear trend {slope:+.3f}/yr (95% {slope - 1.96 * se:+.3f} to {slope + 1.96 * se:+.3f})")  # fmt: skip
    words = {s: len(r["text"].split()) for s, r in rows.items()}
    hits = {s: len(re.findall(US_FRAMES, r["text"], flags=re.I)) for s, r in rows.items()}
    pre = [s for s, r in rows.items() if r["date"] < CPAC_HU and s in lab]
    post = [s for s, r in rows.items() if r["date"] >= CPAC_HU and s in lab]
    fr = _ratio_ci(sum(hits[s] for s in post), na=sum(words[s] for s in post), b=sum(hits[s] for s in pre),
                   nb=sum(words[s] for s in pre))  # fmt: skip
    hr = _ratio_ci(sum(lab[s]["hv"] for s in post), na=len(post), b=sum(lab[s]["hv"] for s in pre), nb=len(pre))
    print(f"US frames per word, post/pre CPAC Hungary: {fr[0]:.2f} (95% {fr[1]:.2f}-{fr[2]:.2f}); "
          f"HV share post/pre: {hr[0]:.2f} (95% {hr[1]:.2f}-{hr[2]:.2f})")  # fmt: skip
    print(f"borrowing supported (frames up, HV share flat): {fr[1] > 1 and hr[1] <= 1 <= hr[2]}")


if __name__ == "__main__":
    {"sample": sample, "code": code, "score": score}[sys.argv[1]]()
