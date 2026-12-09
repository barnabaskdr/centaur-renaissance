"""Build the pilot census frame: every abouthungary speeches-and-remarks page in dl/cdx_abouthungary.txt, fetched
from Wayback, with its published date and paragraphs, into out/frame.jsonl (resumable; no coding happens here).
Arguments: none"""

import gzip
import html
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CDX = Path("dl/cdx_abouthungary.txt")
FRAME = Path("out/frame.jsonl")
UA = {"User-Agent": "Mozilla/5.0 (research probe)"}
SECTION = "abouthungary.hu/speeches-and-remarks/"
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _paths() -> list[tuple[str, str]]:
    seen: dict[str, str] = {}
    for line in CDX.read_text().splitlines():
        url, ts = line.split()
        slug = url.split("?")[0].rstrip("/").partition(SECTION)[2]
        if slug and "/" not in slug:
            seen.setdefault(slug, ts)
    return list(seen.items())


def _get(url: str) -> str:
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                body = r.read()
                # Wayback's id_ replay serves a capture's stored bytes, gzipped when the site sent them gzipped
                return (gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body).decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError) as err:
            print(f"⚠️ retry {url}: {err}", file=sys.stderr)
            time.sleep(15 * (i + 1))
    return ""


def _row(item: tuple[str, str]) -> dict:
    slug, ts = item
    page = _get(f"https://web.archive.org/web/{ts}id_/https://{SECTION}{slug}")
    time.sleep(1)
    # the 2024 template has a meta tag, the 2016-20 one a date div
    m = re.search(r'article:published_time" content="([A-Z][a-z]{2}) (\d{1,2}), (\d{4})"', page) or re.search(
        r'<div class="date">\s*<span>\s*([A-Z][a-z]{2}) (\d{1,2}), (\d{4})', page
    )
    date = f"{m[3]}-{MONTHS.index(str(m[1])) + 1:02d}-{int(m[2]):02d}" if m else ""
    body = re.sub(r"<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", page, flags=re.S | re.I)
    paras = [html.unescape(re.sub(r"<[^>]+>", " ", p)) for p in re.findall(r"<p[^>]*>(.*?)</p>", body, flags=re.S)]
    text = "\n\n".join(p for p in (re.sub(r"\s+", " ", p).strip() for p in paras) if len(p) > 40)
    return {"slug": slug, "date": date, "chars": len(text), "text": text}


def main() -> None:
    """Fetch every frame page not yet in out/frame.jsonl and append its date and text."""
    done = {json.loads(line)["slug"] for line in FRAME.read_text().splitlines()} if FRAME.exists() else set()
    todo = [s for s in _paths() if s[0] not in done]
    print(f"{len(done)} in frame, {len(todo)} to fetch", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=3) as ex, FRAME.open("a") as f:
        for row in ex.map(_row, todo):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    rows = [json.loads(line) for line in FRAME.read_text().splitlines()]
    print(f"✅ {len(rows)} pages, {sum(bool(r['date']) for r in rows)} dated", file=sys.stderr)


if __name__ == "__main__":
    main()
