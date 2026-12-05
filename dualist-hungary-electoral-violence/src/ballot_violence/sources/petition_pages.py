"""List the House-record pages R4 reads for each contested 1896 seat: the member's surname within 600 characters
of a petition word, or the district's name within 600 of a petition or election word. Writes results/…/r4_pages.tsv
before any page is read for grounds."""

import csv
import re
from pathlib import Path

from ballot_violence.sources.house_record_pages import page_text

RESULTS = Path(__file__).parents[3] / "out"
VOLUME_PAGES = {1: 314, 2: 322, 3: 384, 4: 484, 5: 358, 6: 444, 7: 358}
PETITION = re.compile(r"kérvény|igazol|bíráló|biráló", re.IGNORECASE)
ELECTION = re.compile(r"kérvény|igazol|bíráló|biráló|választás", re.IGNORECASE)
WINDOW = 600


def _patterns(row: dict[str, str]) -> list[tuple[re.Pattern[str], re.Pattern[str]]]:
    pairs = [(re.compile(rf"\b{re.escape(row['member'].split()[0])}\b"), PETITION)]
    if row["district"]:
        pairs.append((re.compile(rf"\b{re.escape(row['district'].split(' (')[0])}"), ELECTION))
    return pairs


def main() -> None:
    """Scan every page of volumes 1-7 and write one row per seat and page that matches."""
    with (RESULTS / "petitions_1896.tsv").open() as f:
        seats = list(csv.DictReader(f, delimiter="\t"))
    patterns = {s["member"]: _patterns(row=s) for s in seats}
    rows = []
    for vol, last in VOLUME_PAGES.items():
        for page in range(1, last + 1):
            text = page_text(volume=vol, page=page).replace("-\n", "").replace("\n", " ")
            for member, pairs in patterns.items():
                hit = next(
                    (
                        m.group(0)
                        for term, context in pairs
                        for m in term.finditer(text)
                        if context.search(text[max(0, m.start() - WINDOW) : m.end() + WINDOW])
                    ),
                    None,
                )
                if hit:
                    rows.append((member, vol, page, hit))
    with (RESULTS / "r4_pages.tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["member", "vol", "page", "term"])
        w.writerows(rows)
    print(f"{len(rows)} seat-page rows for {len({r[0] for r in rows})} of {len(seats)} seats")


if __name__ == "__main__":
    main()
