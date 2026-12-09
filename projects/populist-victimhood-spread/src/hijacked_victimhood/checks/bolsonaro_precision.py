"""Hand read of Bolsonaro's broad HV under the rule frozen in probe.md: 20 seeded speeches from his broad-HV labels,
each shown as its most grievance-marked paragraphs, hand-coded in data/bolsonaro_precision.md for victim and
victimiser, with erdogan_precision.py's line and categories. Arguments: sample|show ID|score"""

import json
import random
import re
import sys
from pathlib import Path

from hijacked_victimhood.census.orban_pilot import SEED
from hijacked_victimhood.checks.erdogan_precision import LINE, VICTIMISERS, WINDOW, N

PICK = Path("out/bolsonaro_precision_sample.jsonl")
HAND = Path("data/bolsonaro_precision.md")
MARKERS = (
    r"ataqu|inimig|persegu|injust|vítima|culpa|mentir|imprensa|mídia|esquerda|comunis|socialis|ideologia|gênero"
    r"|Supremo|STF|corrup|PT\b|Lula|ditadura|liberdade|família|cristã|Deus|soberania|Amazônia|ONG|estrangeir"
)


def sample() -> None:
    """Draw the seeded broad-HV speeches and give them blind ids."""
    path = Path("out/bolsonaro_broad_claude.jsonl")
    broad = {j["slug"]: j["hv"] for j in map(json.loads, path.read_text().splitlines())}
    rows = [r for r in map(json.loads, Path("out/bolsonaro_sample.jsonl").read_text().splitlines()) if broad[r["slug"]]]
    picked = random.Random(SEED + 4).sample(sorted(rows, key=lambda r: r["slug"]), N)
    PICK.write_text(
        "".join(json.dumps({"id": f"B{i + 1:02d}", **r}, ensure_ascii=False) + "\n" for i, r in enumerate(picked))
    )
    print(f"✅ {N} of {len(rows)} broad-HV speeches", file=sys.stderr)


def show(pid: str) -> None:
    """Print one speech's most marker-dense paragraphs, in text order, up to the window."""
    r = next(r for r in map(json.loads, PICK.read_text().splitlines()) if r["id"] == pid)
    paras = r["text"].split("\n\n")
    ranked = sorted(range(len(paras)), key=lambda i: -len(re.findall(MARKERS, paras[i], flags=re.I)))
    keep, size = [], 0
    for i in ranked:
        if size >= WINDOW or not re.search(MARKERS, paras[i], flags=re.I):
            break
        keep.append(i)
        size += len(paras[i])
    print(f"{pid} {r['year']}\n\n" + "\n\n".join(paras[i] for i in sorted(keep)))


def score() -> None:
    """Print the in-group victim count against the frozen line and the victimiser mix."""
    codes = [line.split("|") for line in HAND.read_text().splitlines() if re.match(r"\| B\d\d ", line)]
    ingroup = [int(c[2]) for c in codes]
    kinds = [c[3].strip() for c in codes]
    bad = [k for k in kinds if k not in VICTIMISERS]
    if len(codes) != N or bad:
        sys.exit(f"❌ {len(codes)} codes, unknown victimisers {bad}")
    print(f"in-group victim {sum(ingroup)}/{N} (line {LINE}: {sum(ingroup) >= LINE})")
    print("victimisers: " + ", ".join(f"{k} {kinds.count(k)}" for k in VICTIMISERS))


if __name__ == "__main__":
    {"sample": sample, "show": lambda: show(sys.argv[2]), "score": score}[sys.argv[1]]()
