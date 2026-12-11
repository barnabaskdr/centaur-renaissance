"""Merge the Budapesti Közlöny Melléklapja town table into the onset sample; re-running is idempotent.
The gazette is the authority's own return, so where it contradicts a press date it replaces it, per
`docs/county_returns_rule.md`; the press row's own paper and paraphrase are kept in the replaced row's place.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.diffusion.merge_gazette GAZETTE_YAML ONSETS_TSV
"""

import csv
import sys
from pathlib import Path

import yaml

PAPER = "Budapesti Közlöny Melléklapja"
ISSUE = "1873-12-28"
# the table's first page ends at Breznóbánya; everything after it is on 411
FIRST_PAGE_LAST = "Breznóbánya"
# gazette spelling -> the name the sample already carries
SAME = {"Debreczen": "Debrecen"}
COLUMNS = ["place", "level", "county", "onset_date", "grade", "paper", "issue_date", "page", "paraphrase"]


def main(gazette: str, onsets: str) -> None:
    """Merge the gazette rows into the onset sample in place."""
    rows = yaml.safe_load(Path(gazette).read_text())
    with open(onsets, newline="") as f:
        sample = list(csv.DictReader(f, delimiter="\t"))
    by_place = {r["place"]: r for r in sample}
    page, added, replaced = 410, 0, 0
    for g in rows:
        name = SAME.get(g["place"], g["place"])
        if not g["onset"]:
            page = 411 if g["place"] == FIRST_PAGE_LAST else page
            continue
        # the printed range "5-12/8" states a part of a month, so grade B as `docs/onset_rule.md` sets it
        grade = "B" if "-" in g["printed"] else "A"
        new = {
            "place": name,
            "level": "settlement",
            "county": g["county"],
            "onset_date": g["onset"].isoformat(),
            "grade": grade,
            "paper": PAPER,
            "issue_date": ISSUE,
            "page": str(page),
            "paraphrase": f"national return of the 1872-09-14 to 1873-11-01 epidemic, "
            f'"a betegség kiütése napja" column, printed {g["printed"]} with no year',
        }
        old = by_place.get(name)
        if old is None:
            sample.append(new)
            by_place[name] = new
            added += 1
        elif old["paper"] != PAPER and old["onset_date"] != new["onset_date"]:
            new["paraphrase"] += f"; replaces {old['paper']} {old['issue_date']}, {old['onset_date']}"
            old.update(new)
            replaced += 1
        else:
            old.update(new)
        page = 411 if g["place"] == FIRST_PAGE_LAST else page
    sample.sort(key=lambda r: (r["onset_date"], r["place"]))
    with open(onsets, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(sample)
    print({"added": added, "replaced": replaced, "total": len(sample)})


if __name__ == "__main__":
    main(*sys.argv[1:])
