"""Modi and Bolsonaro census pilots under the rule frozen in probe.md: a seeded sample from out/south_index.py's frames
(Modi 5 a quarter, Bolsonaro 20 a year, since his Wayback frame carries only the year), coded by Claude under the
strict and broad codebooks, then the variation line, the per-year series and both levels against Orbán.
Arguments: modi|bolsonaro sample|code|score"""

import json
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hijacked_victimhood.census.orban_pilot import MIN_CHARS, SEED, _quarter
from hijacked_victimhood.census.trump_held import _logit
from hijacked_victimhood.checks.victimiser import _wilson
from hijacked_victimhood.coding.code_llm import _claude_speech
from hijacked_victimhood.sources.fetch_anchor import _text
from hijacked_victimhood.sources.orban_english_frame import _get

LEADER = sys.argv[1]
NAME = {"modi": "Modi", "bolsonaro": "Bolsonaro"}[LEADER]
INDEX, SAMPLE = Path(f"out/{LEADER}_index.jsonl"), Path(f"out/{LEADER}_sample.jsonl")
LABELS = {v: Path(f"out/{LEADER}_{v}_claude.jsonl") for v in ("strict", "broad")}
MODI_PAGE = "https://www.pmindia.gov.in/en/news_updates/"
# gov.br's footer and share boxes sit in <p> tags too
DROP = ("Compartilhe", "Todos os direitos", "Acesso à informação", "pmindia.gov.in", "English rendering of PM")
PUBLISHED = re.compile(r"Publicado em\s*(\d{2})/(\d{2})/(\d{4})")


def _modi(r: dict) -> dict:
    page = _get(MODI_PAGE + r["slug"] + "/")
    body = page.split("class='news-bg'", 1)[-1]
    return {**r, "text": "\n\n".join(p for p in _text(body).split("\n\n") if not any(d in p for d in DROP))}


def _bolsonaro(r: dict) -> dict:
    page = _get(f"https://web.archive.org/web/{r['ts']}id_/{r['url']}")
    m = PUBLISHED.search(page)
    date = f"{m[3]}-{m[2]}-{m[1]}" if m else f"{r['year']}-07-01"
    return {**r, "date": date, "dated": bool(m),
            "text": "\n\n".join(p for p in _text(page).split("\n\n") if not any(d in p for d in DROP))}  # fmt: skip


def sample() -> None:
    """Walk each stratum's speeches in seeded order, fetching until its quota reaches the length floor."""
    rng = random.Random(SEED)
    index = [json.loads(line) for line in INDEX.read_text().splitlines()]
    stratum, quota, read = (
        (lambda r: _quarter(r["date"]), 5, _modi) if LEADER == "modi" else (lambda r: r["year"], 20, _bolsonaro)
    )
    picked = []
    for s in sorted({stratum(r) for r in index}):
        ins = sorted((r for r in index if stratum(r) == s), key=lambda r: r["slug"])
        rng.shuffle(ins)
        got = []
        for r in ins:
            row = read(r)
            if len(row["text"]) >= MIN_CHARS:
                got.append({**row, "chars": len(row["text"])})
            if len(got) == quota:
                break
        print(f"{s}: {len(got)}", file=sys.stderr)
        picked += got
    SAMPLE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked))
    print(f"✅ {len(picked)} speeches", file=sys.stderr)


def code() -> None:
    """Code the sample with Claude under both codebooks, resuming from earlier labels."""
    rows = [json.loads(line) for line in SAMPLE.read_text().splitlines()]
    for variant, path in LABELS.items():
        done = {json.loads(line)["slug"] for line in path.read_text().splitlines()} if path.exists() else set()
        todo = [r for r in rows if r["slug"] not in done]
        with ThreadPoolExecutor(max_workers=8) as ex, path.open("a") as f:
            for r, lab in zip(
                todo,
                ex.map(
                    lambda r: _claude_speech(NAME, text=r["text"], variant=variant),  # noqa: B023 - run in loop
                    todo,
                ),
                strict=True,
            ):
                f.write(json.dumps({"slug": r["slug"], **lab}) + "\n")
                f.flush()
        print(f"✅ {variant}: {len(done) + len(todo)} coded of {len(rows)}", file=sys.stderr)


def _labels(path: Path) -> dict[str, int]:
    return {j["slug"]: j["hv"] for j in map(json.loads, path.read_text().splitlines())}


def score() -> None:
    """Print coverage, both shares by year, the frozen variation line and each codebook's level against Orbán."""
    rows = [json.loads(line) for line in SAMPLE.read_text().splitlines()]
    orb = {r["slug"]: r for r in map(json.loads, Path("out/held_sample.jsonl").read_text().splitlines())}
    orb_labels = {"strict": _labels(Path("out/held_strict_claude.jsonl")),
                  "broad": _labels(Path("out/orban_broad_claude.jsonl"))}  # fmt: skip
    print(f"sample {len(rows)}; dated from the page {sum(r.get('dated', True) for r in rows)}")
    for variant, path in LABELS.items():
        lab = _labels(path)
        got = [r for r in rows if r["slug"] in lab]
        k = sum(lab[r["slug"]] for r in got)
        lo, hi = _wilson(k, n=len(got))
        line = f" (variation line 0.10-0.90: {0.1 <= k / len(got) <= 0.9})" if variant == "strict" else ""
        print(f"{variant}: coded {len(got)}/{len(rows)}, HV {k} ({k / len(got):.2f}, 95% {lo:.2f}-{hi:.2f}){line}")
        for y in sorted({r["date"][:4] for r in got}):
            ys = [lab[r["slug"]] for r in got if r["date"][:4] == y]
            print(f"  {y}: HV {sum(ys)}/{len(ys)}")
        keep = [s for s in orb if s in orb_labels[variant]]
        y = np.array([lab[r["slug"]] for r in got] + [orb_labels[variant][s] for s in keep], dtype=float)
        who = np.array([1.0] * len(got) + [0.0] * len(keep))
        ln = np.log([r["chars"] for r in got] + [orb[s]["chars"] for s in keep])
        b, se = _logit(np.column_stack([np.ones_like(y), who, ln]), y=y)
        lo, hi = b[1] - 1.96 * se[1], b[1] + 1.96 * se[1]
        print(f"  {NAME} against Orbán ({len(keep)} held-out), length held fixed: odds ratio {math.exp(b[1]):.2f} "
              f"(95% {math.exp(lo):.2f}-{math.exp(hi):.2f}); levels differ: {lo > 0 or hi < 0}")  # fmt: skip


if __name__ == "__main__":
    {"sample": sample, "code": code, "score": score}[sys.argv[2]]()
