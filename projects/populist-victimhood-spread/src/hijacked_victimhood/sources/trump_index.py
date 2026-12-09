"""Index every Trump "Spoken Addresses and Remarks" document on the American Presidency Project, both terms through
2025, into out/trump_index.jsonl (slug, date, title; no transcript is fetched here). Arguments: none"""

import html
import json
import re
from pathlib import Path

from hijacked_victimhood.sources.orban_english_frame import MONTHS, _get

INDEX = Path("out/trump_index.jsonl")
SEARCH = "https://www.presidency.ucsb.edu/advanced-search"
# person ids of the 1st and 2nd terms; category 8 is Spoken Addresses and Remarks
TERMS = (("200301", "01-20-2017", "01-20-2021"), ("375125", "01-20-2025", "12-31-2025"))
ROW = re.compile(
    r"start-date-time-value[^>]*>\s*(\w{3}) (\d{1,2}), (\d{4})\s*</td>.*?views-field-title[^>]*>\s*"
    r'<a href="/documents/([^"]+)">([^<]*)</a>',
    re.S,
)


def main() -> None:
    """Page through both terms' listings and write one row per document."""
    rows: dict[str, dict] = {}
    for person, first, last in TERMS:
        for page in range(100):
            url = (f"{SEARCH}?field-keywords=&from%5Bdate%5D={first}&to%5Bdate%5D={last}&person2={person}"
                   f"&category2%5B%5D=8&items_per_page=100&page={page}")  # fmt: skip
            found = ROW.findall(_get(url))
            for mon, day, year, slug, title in found:
                date = f"{year}-{MONTHS.index(mon) + 1:02d}-{int(day):02d}"
                rows.setdefault(slug, {"slug": slug, "date": date, "title": html.unescape(title).strip()})
            print(f"{person} page {page}: {len(found)}")
            if len(found) < 100:
                break
    INDEX.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in sorted(rows.values(), key=lambda r: (r["date"], r["slug"]))
        )
    )
    print(f"✅ {len(rows)} documents")


if __name__ == "__main__":
    main()
