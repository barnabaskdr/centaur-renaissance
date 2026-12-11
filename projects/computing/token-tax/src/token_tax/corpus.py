"""Read the step 01 cells, one JSONL file per (source, language) and each row a unit with `unit_id`, `key` and `text`."""

import json
from dataclasses import dataclass
from pathlib import Path

from token_tax.store import WORK

CORPUS = WORK / "01-corpus"
# Sources whose unit is a whole document. The others are sentences or segments, grouped by `doc_id` where present.
WHOLE_DOCUMENT = frozenset({"eurlex", "parlamint", "wikipedia"})


@dataclass(frozen=True, slots=True)
class Cell:
    source: str
    lang: str
    path: Path


def cells() -> list[Cell]:
    """Return every corpus cell, failing if step 01 has not finished."""
    if not (CORPUS / "manifest.sha256").exists():
        raise FileNotFoundError("step 01 has no manifest.sha256, so run steps/01-corpus/run.py first")
    return [
        Cell(source=p.parent.name, lang=p.stem, path=p) for p in sorted(CORPUS.glob("*/*.jsonl")) if p.stem != "missing"
    ]


def read_cell(cell: Cell) -> list[dict]:
    """Return a cell's rows in file order."""
    with cell.path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def word_count(text: str) -> int:
    """Count whitespace-delimited words, punctuation attached, as the fertility denominator."""
    return len(text.split())


def chunks(units: list[str], *, texts: dict[str, str], limit: int) -> list[list[str]]:
    """Group unit IDs in order into chunks whose joined English text stays within `limit` characters."""
    out: list[list[str]] = [[]]
    size = 0
    for unit in units:
        length = len(texts[unit]) + 1
        if out[-1] and size + length > limit:
            out.append([])
            size = 0
        out[-1].append(unit)
        size += length
    return [chunk for chunk in out if chunk]
