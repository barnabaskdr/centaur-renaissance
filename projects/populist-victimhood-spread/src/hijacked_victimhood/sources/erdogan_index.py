"""Index every Erdoğan speech listed on tccb.gov.tr from 2017 to 2025 into out/erdogan_index.jsonl (slug, date,
title; no transcript is fetched here), paging the newest-first list until it passes 2017. Arguments: none"""

import html
import json
import re
from pathlib import Path

from hijacked_victimhood.sources.orban_english_frame import _get

INDEX = Path("out/erdogan_index.jsonl")
LIST = "https://www.tccb.gov.tr/receptayyiperdogan/konusmalar/?&page="
ROW = re.compile(r'<dt class="date">(\d{2})\.(\d{2})\.(\d{4})</dt>\s*<dd><a href="/konusmalar/353/([^"]+)">([^<]*)</a>')
FIRST, LAST = "2017-01-01", "2025-12-31"


def main() -> None:
    """Page the list newest first, keeping speeches inside the window, and stop once a page is all older."""
    rows: dict[str, dict] = {}
    for page in range(1, 1000):
        found = ROW.findall(_get(LIST + str(page)))
        dates = [f"{y}-{m}-{d}" for d, m, y, _, _ in found]
        for date, (_, _, _, slug, title) in zip(dates, found, strict=True):
            if FIRST <= date <= LAST:
                rows.setdefault(slug, {"slug": slug, "date": date, "title": html.unescape(title).strip()})
        if page % 20 == 0:
            print(f"page {page}: {dates[-1] if dates else 'empty'}")
        if not found or max(dates) < FIRST:
            break
    INDEX.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in sorted(rows.values(), key=lambda r: (r["date"], r["slug"]))
        )
    )
    print(f"✅ {len(rows)} speeches")


if __name__ == "__main__":
    main()
