"""Turkish recall check under the rule frozen in probe.md: seeded tccb.gov.tr speeches outside the Erdoğan pilot,
half chosen by a keyword screen, cut to one passage window each, hand-coded in tr_recall_hand.csv before the coder
runs, then coded by Claude under the strict codebook. Arguments: sample|show|code|score"""

import csv
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hijacked_victimhood.census.erdogan_pilot import FIRST, INDEX, _speech
from hijacked_victimhood.census.erdogan_pilot import SAMPLE as PILOT
from hijacked_victimhood.census.orban_pilot import MIN_CHARS, SEED
from hijacked_victimhood.coding.code_llm import _claude_speech

WINDOWS, LABELS, HAND = Path("out/tr_recall.jsonl"), Path("out/tr_recall_claude.jsonl"), Path("out/tr_recall_hand.csv")
SCREEN = re.compile(r"LGBT|sapkın|eşcinsel|aile düşman|toplumsal cinsiyet|cinsiyetsiz|ahlaksız", re.I)
PER_ARM, WINDOW, CHUNK = 15, 2500, 40
RECALL_LINE, FP_LINE, MIN_HV = 0.70, 0.20, 5


def _window(paras: list[str], *, start: int) -> str:
    out = []
    for p in paras[start:]:
        out.append(p)
        if sum(map(len, out)) >= WINDOW:
            break
    return "\n\n".join(out)


def sample() -> None:
    """Fetch seeded non-pilot speeches until each arm holds fifteen, and cut one window from each."""
    rng = random.Random(SEED + 2)
    pilot = {json.loads(line)["slug"] for line in PILOT.read_text().splitlines()}
    pool = [r for r in map(json.loads, INDEX.read_text().splitlines()) if r["date"] >= FIRST and r["slug"] not in pilot]
    rng.shuffle(pool)
    arms: dict[str, list[dict]] = {"screen": [], "random": []}
    for i in range(0, len(pool), CHUNK):
        chunk = pool[i : i + CHUNK]
        with ThreadPoolExecutor(max_workers=4) as ex:
            texts = list(ex.map(lambda r: _speech(r["slug"]), chunk))
        for r, text in zip(chunk, texts, strict=True):
            paras = text.split("\n\n")
            hit = next((k for k, p in enumerate(paras) if SCREEN.search(p)), None)
            if len(text) < MIN_CHARS:
                continue
            arm = "screen" if hit is not None else "random"
            if len(arms[arm]) < PER_ARM:
                start = max(0, hit - 1) if hit is not None else rng.randrange(len(paras))
                arms[arm].append(
                    {**r, "arm": arm, "chars": len(text), "text": text, "window": _window(paras, start=start)}
                )
        print(f"fetched {i + len(chunk)}: screen {len(arms['screen'])}, random {len(arms['random'])}", file=sys.stderr)
        if all(len(a) == PER_ARM for a in arms.values()):
            break
    rows = sorted(arms["screen"] + arms["random"], key=lambda r: r["slug"])
    WINDOWS.write_text(
        "".join(json.dumps({"id": f"T{k:02d}", **r}, ensure_ascii=False) + "\n" for k, r in enumerate(rows))
    )
    print(f"✅ {len(rows)} windows", file=sys.stderr)


def show() -> None:
    """Print each window with its id, and no arm, for hand coding."""
    for r in map(json.loads, WINDOWS.read_text().splitlines()):
        print(f"=== {r['id']} {r['date']}\n{r['window']}\n")


def code() -> None:
    """Code every window and every full speech with Claude under the strict codebook."""
    rows = [json.loads(line) for line in WINDOWS.read_text().splitlines()]
    jobs = [(r["id"], unit, r[unit]) for r in rows for unit in ("window", "text")]
    with ThreadPoolExecutor(max_workers=8) as ex:
        labs = list(ex.map(lambda j: _claude_speech("Erdoğan", text=j[2], variant="strict"), jobs))
    LABELS.write_text(
        "".join(json.dumps({"id": i, "unit": u, **lab}) + "\n" for (i, u, _), lab in zip(jobs, labs, strict=True))
    )
    print(f"✅ {len(labs)} labels", file=sys.stderr)


def score() -> None:
    """Print window-level recall and false positives against the hand codes, then the full-speech line."""
    hand = {r["id"]: int(r["hv"]) for r in csv.DictReader(HAND.open())}
    arm = {r["id"]: r["arm"] for r in map(json.loads, WINDOWS.read_text().splitlines())}
    lab = {(j["id"], j["unit"]): j["hv"] for j in map(json.loads, LABELS.read_text().splitlines())}
    pos, neg = [i for i in hand if hand[i]], [i for i in hand if not hand[i]]
    rec = sum(lab[i, "window"] for i in pos) / len(pos) if pos else 0.0
    fp = sum(lab[i, "window"] for i in neg) / len(neg) if neg else 0.0
    print(f"hand HV {len(pos)}/{len(hand)} (screen {sum(arm[i] == 'screen' for i in pos)}); window recall "
          f"{rec:.2f} (line {RECALL_LINE}), false positives {fp:.2f} (line {FP_LINE})")  # fmt: skip
    verdict = "inconclusive" if len(pos) < MIN_HV else "pass" if rec >= RECALL_LINE and fp <= FP_LINE else "fail"
    print(f"Turkish recall check: {verdict}")
    full = sum(lab[i, "text"] for i in pos)
    print(f"full speeches holding a hand-HV window coded HV: {full}/{len(pos)}; hand-0 speeches coded HV "
          f"{sum(lab[i, 'text'] for i in neg)}/{len(neg)}")  # fmt: skip


if __name__ == "__main__":
    {"sample": sample, "show": show, "code": code, "score": score}[sys.argv[1]]()
