"""Length-controlled held-out Trump test under the rule frozen in probe.md: seeded draws of first-term and 2025
remarks outside the pilot, coded by Claude under the strict codebook, then logistic models of HV on term, and on
leader against Orbán's held set, each with log length. Arguments: sample|code|score; code takes a cap"""

import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hijacked_victimhood.census.orban_pilot import MIN_CHARS, SEED
from hijacked_victimhood.census.trump_pilot import INDEX, TERM2
from hijacked_victimhood.coding.code_llm import _claude_speech
from hijacked_victimhood.sources.fetch_anchor import APP, _text
from hijacked_victimhood.sources.orban_english_frame import _get

SAMPLE, LABELS = Path("out/trump_held_sample.jsonl"), Path("out/trump_held_strict_claude.jsonl")
PER_TERM = 200


def sample() -> None:
    """Walk each term's non-pilot documents in seeded order, fetching until PER_TERM reach the length floor."""
    pilot = {json.loads(line)["slug"] for line in Path("out/trump_sample.jsonl").read_text().splitlines()}
    index = [r for r in map(json.loads, INDEX.read_text().splitlines()) if r["slug"] not in pilot]
    rng, picked = random.Random(SEED + 1), []
    for second in (False, True):
        pool = sorted((r for r in index if (r["date"] >= TERM2) == second), key=lambda r: r["slug"])
        rng.shuffle(pool)
        got = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            # chunks of 40, since map submits every job at once and the pool far exceeds the draw
            for i in range(0, len(pool), 40):
                chunk = pool[i : i + 40]
                for r, page in zip(chunk, ex.map(lambda r: _get(APP + r["slug"]), chunk), strict=True):
                    text = _text(page)
                    if len(text) >= MIN_CHARS and len(got) < PER_TERM:
                        got.append({**r, "chars": len(text), "text": text})
                if len(got) == PER_TERM:
                    break
        print(f"term {1 + second}: {len(got)}", file=sys.stderr)
        picked += got
    SAMPLE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked))
    print(f"✅ {len(picked)} speeches", file=sys.stderr)


def code() -> None:
    """Code the held set with Claude under the strict codebook, resuming from earlier labels."""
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


def _logit(x: np.ndarray, *, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Newton-Raphson maximum likelihood; returns coefficients and their standard errors
    b = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ b))
        h = x.T @ (x * (p * (1 - p))[:, None])
        b = b + np.linalg.solve(h, x.T @ (y - p))
    return b, np.sqrt(np.diag(np.linalg.inv(h)))


def _line(name: str, *, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    b, se = _logit(x, y=y)
    lo, hi = b[1] - 1.96 * se[1], b[1] + 1.96 * se[1]
    print(f"{name}: odds ratio {math.exp(b[1]):.2f} (95% {math.exp(lo):.2f}-{math.exp(hi):.2f}), "
          f"log-length odds ratio {math.exp(b[2]):.2f} per e-fold")  # fmt: skip
    return lo, hi


def score() -> None:
    """Print coverage, raw shares, and the frozen term and leader lines with log length as covariate."""
    rows = list(map(json.loads, SAMPLE.read_text().splitlines()))
    lab = {j["slug"]: j["hv"] for j in map(json.loads, LABELS.read_text().splitlines())}
    rows = [r for r in rows if r["slug"] in lab]
    print(f"coded {len(lab)}/{len(SAMPLE.read_text().splitlines())}")
    t2 = np.array([r["date"] >= TERM2 for r in rows], dtype=float)
    y = np.array([lab[r["slug"]] for r in rows], dtype=float)
    ln = np.log([r["chars"] for r in rows])
    print(
        f"HV first term {int(y[t2 == 0].sum())}/{int((t2 == 0).sum())}, second {int(y[t2 == 1].sum())}/{int(t2.sum())}"
    )
    lo, _ = _line("second against first term", x=np.column_stack([np.ones_like(y), t2, ln]), y=y)
    print(f"HV rises in the second term, length held fixed (interval above 0): {lo > 0}")
    orb = {r["slug"]: r for r in map(json.loads, Path("out/held_sample.jsonl").read_text().splitlines())}
    olab = {j["slug"]: j["hv"] for j in map(json.loads, Path("out/held_strict_claude.jsonl").read_text().splitlines())}
    oy = np.array([olab[s] for s in orb if s in olab], dtype=float)
    oln = np.log([orb[s]["chars"] for s in orb if s in olab])
    yy, trump = np.concatenate([y, oy]), np.concatenate([np.ones_like(y), np.zeros_like(oy)])
    lo, hi = _line("Trump against Orbán", x=np.column_stack([np.ones_like(yy), trump, np.concatenate([ln, oln])]), y=yy)
    print(f"levels differ, length held fixed (interval excludes 0): {lo > 0 or hi < 0}")


if __name__ == "__main__":
    {"sample": sample, "code": code, "score": score}[sys.argv[1]]()
