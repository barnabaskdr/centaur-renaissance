"""Hand precision check under the rule frozen in probe.md: 20 seeded speeches from Erdoğan's broad-HV labels, each
shown as its most grievance-marked paragraphs, hand-coded in data/erdogan_precision.md for victim and victimiser.
Arguments: sample|show ID|score"""

import json
import random
import re
import sys
from pathlib import Path

from hijacked_victimhood.census.orban_pilot import SEED

PICK = Path("out/precision_sample.jsonl")
HAND = Path("data/erdogan_precision.md")
N, LINE, WINDOW = 20, 14, 3000
MARKERS = (
    r"saldır|düşman|oyun|terör|Batı|emperyal|mağdur|zulüm|haksız|kuşat|operasyon|darbe|tuzak|bedel|ezil|sömür"
    r"|dış güç|küresel|lobi|faiz|CHP|muhalefet|FETÖ|PKK|İsrail|Gazze"
)
VICTIMISERS = ("foreign", "terrorist", "domestic-elite", "marginalised", "none")


def sample() -> None:
    """Draw the seeded broad-HV speeches and give them blind ids."""
    broad = {
        j["slug"]: j["hv"] for j in map(json.loads, Path("out/erdogan_broad_claude.jsonl").read_text().splitlines())
    }
    rows = [r for r in map(json.loads, Path("out/erdogan_sample.jsonl").read_text().splitlines()) if broad[r["slug"]]]
    picked = random.Random(SEED + 3).sample(sorted(rows, key=lambda r: r["slug"]), N)
    PICK.write_text(
        "".join(json.dumps({"id": f"P{i + 1:02d}", **r}, ensure_ascii=False) + "\n" for i, r in enumerate(picked))
    )
    print(f"✅ {N} of {len(rows)} broad-HV speeches", file=sys.stderr)


def show(pid: str) -> None:
    """Print one speech's most marker-dense paragraphs, in text order, up to the window."""
    r = next(r for r in map(json.loads, PICK.read_text().splitlines()) if r["id"] == pid)
    paras = r["text"].split("\n\n")
    ranked = sorted(range(len(paras)), key=lambda i: -len(re.findall(MARKERS, paras[i])))
    keep, size = [], 0
    for i in ranked:
        if size >= WINDOW or not re.search(MARKERS, paras[i]):
            break
        keep.append(i)
        size += len(paras[i])
    print(f"{pid} {r['date']}\n\n" + "\n\n".join(paras[i] for i in sorted(keep)))


def score() -> None:
    """Print the in-group victim count against the frozen line and the victimiser mix."""
    codes = [line.split("|") for line in HAND.read_text().splitlines() if re.match(r"\| P\d\d ", line)]
    ingroup = [int(c[2]) for c in codes]
    kinds = [c[3].strip() for c in codes]
    bad = [k for k in kinds if k not in VICTIMISERS]
    if len(codes) != N or bad:
        sys.exit(f"❌ {len(codes)} codes, unknown victimisers {bad}")
    print(f"in-group victim {sum(ingroup)}/{N} (line {LINE}: {sum(ingroup) >= LINE})")
    print("victimisers: " + ", ".join(f"{k} {kinds.count(k)}" for k in VICTIMISERS))


if __name__ == "__main__":
    {"sample": sample, "show": lambda: show(sys.argv[2]), "score": score}[sys.argv[1]]()
