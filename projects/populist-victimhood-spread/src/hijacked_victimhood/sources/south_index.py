"""Index the Modi and Bolsonaro frames (slug, date or year, title; no speech is fetched here): pmindia.gov.in's
English `pmspeech` list through its admin-ajax paging, 2018-25, and Wayback's captures of gov.br's Planalto speech
pages, 2019-22. Writes out/modi_index.jsonl and out/bolsonaro_index.jsonl. Arguments: modi|bolsonaro"""

import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from hijacked_victimhood.sources.orban_english_frame import UA, _get

MODI_INDEX, BOLSONARO_INDEX = Path("out/modi_index.jsonl"), Path("out/bolsonaro_index.jsonl")
AJAX = "https://www.pmindia.gov.in/wp-admin/admin-ajax.php"
MODI_ROW = re.compile(
    r'<h3><a href="https://www\.pmindia\.gov\.in/en/news_updates/([^/?"]+)/\?[^"]*" title="([^"]*)">.*?'
    r'class="date">(\w{3}) (\d{2}), (\d{4})<',
    re.S,
)
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MODI_WINDOW = ("2018-01-01", "2025-12-31")
CDX = (
    "https://web.archive.org/cdx/search/cdx?url=gov.br/planalto/pt-br/acompanhe-o-planalto/discursos/"
    "&matchType=prefix&collapse=urlkey&fl=original,timestamp&filter=statuscode:200&limit=5000"
)
SPEECH = re.compile(r"/discursos/(2019|2020|2021|2022)/([a-z0-9-]+)$")


def _page(n: int) -> str:
    data = urllib.parse.urlencode(
        {"action": "infinite_scroll_speeches", "page_no": n, "tag": "pmspeech", "loop_file": 10, "language": "en"}
    ).encode()
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(AJAX, data=data, headers=UA), timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError) as err:
            print(f"⚠️ retry page {n}: {err}", file=sys.stderr)
            time.sleep(15 * (i + 1))
    raise OSError(f"pmindia page {n} kept failing")


def modi() -> None:
    """Page the newest-first list ten at a time, keeping speeches in the window, until a page is all older."""
    rows: dict[str, dict] = {}
    for n in range(1, 1000):
        found = MODI_ROW.findall(_page(n))
        dates = [f"{y}-{MONTHS.index(m) + 1:02d}-{d}" for _, _, m, d, y in found]
        for (slug, title, *_), date in zip(found, dates, strict=True):
            if MODI_WINDOW[0] <= date <= MODI_WINDOW[1]:
                rows.setdefault(slug, {"slug": slug, "date": date, "title": html.unescape(title).strip()})
        if not found or max(dates) < MODI_WINDOW[0]:
            break
    MODI_INDEX.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()))
    print(f"✅ {len(rows)} Modi speeches, last page {n}", file=sys.stderr)


def bolsonaro() -> None:
    """Keep each 2019-22 speech page's earliest capture whose slug names the president, not the vice-president."""
    rows: dict[str, dict] = {}
    for line in sorted(_get(CDX).splitlines(), key=lambda x: x.split()[1]):
        url, ts = line.split()
        m = SPEECH.search(url.split("?")[0].rstrip("/"))
        if m and ("presidente-da-republica" in m[2] or "bolsonaro" in m[2]) and "vice-presidente" not in m[2]:
            rows.setdefault(m[2], {"slug": m[2], "year": m[1], "ts": ts, "url": url})
    BOLSONARO_INDEX.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    years = {y: sum(r["year"] == y for r in rows.values()) for y in ("2019", "2020", "2021", "2022")}
    print(f"✅ {len(rows)} Bolsonaro pages, by year {years}", file=sys.stderr)


if __name__ == "__main__":
    {"modi": modi, "bolsonaro": bolsonaro}[sys.argv[1]]()
