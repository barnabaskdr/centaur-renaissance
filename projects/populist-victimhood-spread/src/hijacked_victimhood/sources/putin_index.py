"""Index every Putin transcript listed on en.kremlin.ru from 2018 to 2025 into out/putin_index.jsonl (slug, date,
title; no transcript is fetched here), paging the newest-first list until it passes 2018. Arguments: none"""

import html
import json
import re
from pathlib import Path

from hijacked_victimhood.sources.orban_english_frame import _get

INDEX = Path("out/putin_index.jsonl")
LIST = "http://en.kremlin.ru/events/president/transcripts/page/"
ROW = re.compile(
    r'<a href="/events/president/transcripts/(\d+)" rel="bookmark" itemprop="url"><span class="entry-title p-name" '
    r'itemprop="name">([^<]*)</span>.*?datetime="(\d{4}-\d{2}-\d{2})"',
    re.S,
)
FIRST, LAST = "2018-01-01", "2025-12-31"


def main() -> None:
    """Page the list newest first, keeping transcripts inside the window, and stop once a page is all older."""
    rows: dict[str, dict] = {}
    for page in range(1, 1000):
        found = ROW.findall(_get(LIST + str(page)))
        for slug, title, date in found:
            if FIRST <= date <= LAST:
                rows.setdefault(slug, {"slug": slug, "date": date, "title": html.unescape(title).strip()})
        if page % 25 == 0:
            print(f"page {page}: {found[-1][2] if found else 'empty'}")
        if not found or max(d for _, _, d in found) < FIRST:
            break
    INDEX.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in sorted(rows.values(), key=lambda r: (r["date"], r["slug"]))
        )
    )
    print(f"✅ {len(rows)} transcripts")


if __name__ == "__main__":
    main()
