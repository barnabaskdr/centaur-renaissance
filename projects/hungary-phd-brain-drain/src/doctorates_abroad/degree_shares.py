"""The six text-searched universities' share of Hungarian doctoral degrees, from the education ministry's FIR tables
(3.6.2 to 2012, 3.6.2.1 to 2019, 3.3 from 2020, all study modes), read as CSV copies of the published spreadsheets.
Arguments: none   (from the probe folder; reads out/fir/csv/)"""

import csv
import re
from pathlib import Path

from doctorates_abroad.share_abroad import NATIONAL

CSV = Path("out/fir/csv")
UNIVERSITIES = ("Semmelweis Egyetem", "Eötvös Loránd Tudományegyetem", "Szegedi Tudományegyetem", "Debreceni Egyetem",
                "Pécsi Tudományegyetem", "Budapesti Műszaki és Gazdaságtudományi Egyetem")  # fmt: skip
GRAND = ("Mindösszesen", "Végösszeg")


def _num(cell: str) -> int:
    return round(float(cell)) if re.fullmatch(r"-?\d+(\.\d+)?", cell.strip()) else 0


# FIR 3.3: one row per institution, faculty and qualification; column 4 is the level, column 7 the count.
def _per_level_rows(rows: list[list[str]]) -> tuple[dict[str, int], int]:
    six = dict.fromkeys(UNIVERSITIES, 0)
    total = 0
    for r in rows[3:]:
        if len(r) > 7 and "doktor" in r[4].lower():
            total += _num(r[7])
            if r[1] in six:
                six[r[1]] += _num(r[7])
    return six, total


# FIR 3.6.2 and 3.6.2.1: a doctoral column; an institution's total is the largest value on a row it names.
def _per_institution_rows(rows: list[list[str]]) -> tuple[dict[str, int], int]:
    head = next(r for r in rows if any(re.search(r"phd", c, re.I) for c in r))
    col = next(i for i, c in enumerate(head) if re.search(r"phd", c, re.I))
    label = 1 if head[0].startswith("Fenntartó") else 0
    six = dict.fromkeys(UNIVERSITIES, 0)
    total = 0
    for r in rows:
        if len(r) <= col:
            continue
        name = r[label] if r[label] else r[0]
        if name.startswith(GRAND):
            total = _num(r[col])
        for u in UNIVERSITIES:
            if r[label].startswith(u):
                six[u] = max(six[u], _num(r[col]))
    return six, total


def by_year() -> dict[int, tuple[dict[str, int], int]]:
    """Each FIR year's doctorates at each of the six universities and nationally."""
    out = {}
    for path in sorted(CSV.glob("*.csv")):
        if "_1_14" in path.name:
            continue
        year = int(re.findall(r"\d{4}", path.name)[0])
        rows = list(csv.reader(path.open()))
        out[year] = _per_level_rows(rows) if "_3_3" in path.name else _per_institution_rows(rows)
    return out


def _complete(years: dict[int, tuple[dict[str, int], int]]) -> dict[int, tuple[dict[str, int], int]]:
    # A blank doctoral cell for one of the six (Pécs 2013-14, BME 2008) is a reporting gap, not zero degrees.
    return {y: v for y, v in years.items() if all(v[0].values())}


def six_weight() -> float:
    """The six universities' pooled share of doctorates over the FIR years where all six report doctorates."""
    years = _complete(by_year())
    return sum(sum(s.values()) for s, _ in years.values()) / sum(t for _, t in years.values())


def main() -> None:
    """Print each year's six-university and national doctorates, the national check and the pooled share."""
    for year, (six, total) in by_year().items():
        n = sum(six.values())
        print(f"{year}: six {n:5d} of {total:5d} ({n / total:.1%}); Eurostat {NATIONAL.get(year)}; "
              + ", ".join(f"{u.split()[0]} {v}" for u, v in six.items()))  # fmt: skip
    years = by_year()
    print(f"years with a reporting gap, left out: {sorted(set(years) - set(_complete(years)))}")
    print(f"pooled six-university share: {six_weight():.3f}")


if __name__ == "__main__":
    main()
