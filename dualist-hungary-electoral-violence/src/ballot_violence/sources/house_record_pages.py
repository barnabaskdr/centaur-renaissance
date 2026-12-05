"""Print the OCR text of pages of the 1896-1901 House record, digitised by the Bavarian State Library, caching the hOCR.
Usage: house_record_pages.py VOLUME FIRST [LAST]; VOLUME 1 is bsb11789020 and later volumes follow on in sequence."""

import sqlite3
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

import httpx

OCR = "https://api.digitale-sammlungen.de/ocr/bsb{n}/{page}"
FIRST_ID = 11789020
CACHE = Path(__file__).parents[3] / "work/bsb.sqlite"


class _Lines(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[list[str]] = []
        self._word = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        cls = dict(attrs).get("class", "")
        if cls == "ocr_line":
            self.lines.append([])
        self._word = cls == "ocrx_word"

    def handle_data(self, data: str) -> None:
        if self._word and self.lines and data.strip():
            self.lines[-1].append(data.strip())


def page_text(volume: int, *, page: int) -> str:
    """Return one page's OCR text, a line per OCR line."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(CACHE) as db:
        db.execute("create table if not exists page (vol int, page int, html text, primary key (vol, page))")
        row = db.execute("select html from page where vol = ? and page = ?", (volume, page)).fetchone()
        if row is None:
            html = httpx.get(OCR.format(n=FIRST_ID + volume - 1, page=page), timeout=60).raise_for_status().text
            db.execute("insert into page values (?, ?, ?)", (volume, page, html))
            time.sleep(0.3)
        else:
            html = row[0]
    p = _Lines()
    p.feed(html)
    return "\n".join(" ".join(w) for w in p.lines if w)


def main() -> None:
    """Print the pages asked for."""
    vol, first = int(sys.argv[1]), int(sys.argv[2])
    for page in range(first, int(sys.argv[3] if len(sys.argv) > 3 else first) + 1):
        print(f"=== v{vol} p{page}\n{page_text(volume=vol, page=page)}")


if __name__ == "__main__":
    main()
