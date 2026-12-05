"""Hungarian-trained share abroad on recent employment records only, and by doctoral field from the department name.
Reads orcid_harvest.py's JSONL with share_abroad.py's and training_split.py's frozen rules; these cuts are frozen in
probe.md before this ran.
Arguments: none   (from the probe folder)"""

import json
import re

from doctorates_abroad.share_abroad import BANDS, DOCTORATE, ROWS, degree_year, latest_country, wilson
from doctorates_abroad.training_split import boot, training, weighted

RECENT = 2020
# First match wins, tried in this order on the doctoral education's department and organisation names.
FIELDS = [
    ("medicine", re.compile(r"medic|orvos|health|egészség|pharm|gyógyszer|dent|fogorv|clinic|klinik|semmelweis", re.I)),
    ("science-engineering", re.compile(r"physic|fizik|chem|kémi|biol|math|matemat|engineer|mérnök|informat|comput|"
                                       r"earth|föld|geo|természet|science|technolog|agri|mezőgazd|vet|állatorv", re.I)),
    ("social-humanities", re.compile(r"law|jog|econ|közgazd|social|társadalom|szociol|hist|történ|philos|filozóf|"
                                     r"lingu|nyelv|liter|irodal|psych|pszich|educat|nevel|polit|bölcs|human|art|műv", re.I)),
]  # fmt: skip


def field(edu: list[dict], *, year: int) -> str:
    """The field of the record's earliest Hungarian doctorate ending in its degree year."""
    e = next(e for e in edu if e["country"] == "HU" and DOCTORATE.search(e["role"]) and str(e["end"]) == str(year))
    text = f"{e.get('dept') or ''} {e.get('org') or ''}"
    return next((name for name, rx in FIELDS if rx.search(text)), "unclassified")


def latest_start(emp: list[dict]) -> int:
    """Latest start year among a record's employments, 0 for an undated one."""
    return max(int(e["start"]) if str(e["start"]).isdigit() else 0 for e in emp)


def report(name: str, *, people: list[tuple[int, bool]]) -> None:
    """Print a group's raw share abroad with its Wilson interval, and the reweighted share when every band is filled."""
    k, n = sum(a for _, a in people), len(people)
    a, b = wilson(k, n=n)
    line = f"{name:22} {n:5} {k:5} raw {k / n if n else float('nan'):6.1%} ({a:.1%}–{b:.1%})"
    if all(any(lo <= y <= hi for y, _ in people) for lo, hi in BANDS):
        lo95, hi95 = boot(people)
        line += f"  reweighted {weighted(people):.1%} ({lo95:.1%}–{hi95:.1%})"
    print(line)


def main() -> None:
    """Print the share abroad on recent employment records and by doctoral field."""
    hu, recent, fields = [], [], {}
    for line in ROWS.read_text().splitlines():
        r = json.loads(line)
        year, emp = degree_year(r["edu"]), r["emp"] or []
        country = latest_country(emp)
        if year is None or not 2000 <= year <= 2024 or country is None or training(r["edu"], year=year) != "HU":
            continue
        p = (year, country != "HU")
        hu.append(p)
        if latest_start(emp) >= RECENT:
            recent.append(p)
        fields.setdefault(field(r["edu"], year=year), []).append(p)
    report("hungarian-trained", people=hu)
    report(f"latest start ≥{RECENT}", people=recent)
    for name in ["medicine", "science-engineering", "social-humanities", "unclassified"]:
        report(name, people=fields.get(name, []))


if __name__ == "__main__":
    main()
