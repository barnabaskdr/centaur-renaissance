"""Event-type check under the rule frozen in probe.md: each coded Trump and Orbán held-out speech gets a type from
its title or slug, and the length models of trump_held.py are refitted with type indicators added, to see whether
the term and leader lines survive. Arguments: none"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from hijacked_victimhood.census.trump_held import LABELS, SAMPLE, _logit
from hijacked_victimhood.census.trump_pilot import TERM2

# first match wins; the order puts a remark "and an exchange with reporters" under press, not speech
TYPES = (
    ("rally", r"\brally\b"),
    ("interview", r"interview|radio|podcast|television|\btv\b"),
    ("press", r"press|news conference|reporters|statement|briefing"),
    ("speech", r"address|speech|lecture|commencement|remarks (?:at|to|in|before)\b"),
)


def _type(name: str) -> str:
    name = name.lower().replace("-", " ")
    return next((t for t, pat in TYPES if re.search(pat, name)), "other")


def _rows(sample: Path, *, labels: Path, leader: str, key: str) -> list[dict]:
    lab = {j["slug"]: j["hv"] for j in map(json.loads, labels.read_text().splitlines())}
    rows = [r for r in map(json.loads, sample.read_text().splitlines()) if r["slug"] in lab]
    return [{**r, "hv": lab[r["slug"]], "leader": leader, "type": _type(r[key])} for r in rows]


def _fit(name: str, *, rows: list[dict], focus: np.ndarray) -> tuple[float, float]:
    types = sorted({r["type"] for r in rows} - {"other"})
    x = np.column_stack([np.ones(len(rows)), focus, np.log([r["chars"] for r in rows])]
                        + [np.array([r["type"] == t for r in rows], dtype=float) for t in types])  # fmt: skip
    b, se = _logit(x, y=np.array([r["hv"] for r in rows], dtype=float))
    lo, hi = b[1] - 1.96 * se[1], b[1] + 1.96 * se[1]
    print(f"{name}, length and type held fixed: odds ratio {math.exp(b[1]):.2f} "
          f"(95% {math.exp(lo):.2f}-{math.exp(hi):.2f})")  # fmt: skip
    return lo, hi


def main() -> None:
    """Print each type's HV counts by group, then the term and leader lines with type indicators."""
    trump = _rows(SAMPLE, labels=LABELS, leader="trump", key="title")
    orban = _rows(
        Path("out/held_sample.jsonl"), labels=Path("out/held_strict_claude.jsonl"), leader="orban", key="slug"
    )
    for r in trump:
        r["leader"] = "trump2" if r["date"] >= TERM2 else "trump1"
    cells = Counter((r["leader"], r["type"]) for r in trump + orban)
    hits = Counter((r["leader"], r["type"]) for r in trump + orban if r["hv"])
    for g in ("trump1", "trump2", "orban"):
        print(g, "  ".join(f"{t} {hits[g, t]}/{cells[g, t]}" for t, _ in (*TYPES, ("other", ""))))
    lo, _ = _fit(
        "second against first term", rows=trump, focus=np.array([r["leader"] == "trump2" for r in trump], dtype=float)
    )
    print(f"term line survives event type (interval above 0): {lo > 0}")
    both = trump + orban
    lo, hi = _fit("Trump against Orbán", rows=both, focus=np.array([r["leader"] != "orban" for r in both], dtype=float))
    print(f"leader line survives event type (interval excludes 0): {lo > 0 or hi < 0}")


if __name__ == "__main__":
    main()
