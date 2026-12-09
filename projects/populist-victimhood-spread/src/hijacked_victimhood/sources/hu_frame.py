"""Build the Hungarian-original frame: every Orbán speech, interview or statement page of miniszterelnok.hu in
dl/cdx_miniszterelnok.txt, fetched from Wayback, with its published date and paragraphs, into out/hu_frame.jsonl
(resumable; no coding happens here). Arguments: [CAP], CAP bounding new pages per run"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hijacked_victimhood.sources.fetch_anchor import _text
from hijacked_victimhood.sources.orban_english_frame import _get

CDX = Path("dl/cdx_miniszterelnok.txt")
FRAME = Path("out/hu_frame.jsonl")
SITE = "miniszterelnok.hu/"
HU_MONTHS = ("január", "február", "március", "április", "május", "június", "július", "augusztus", "szeptember",
             "október", "november", "december")  # fmt: skip
KINDS = (
    r"^orban-viktor-(beszede|interjuja|a-kossuth|unnepi-beszede|eloadasa|napirend-elotti|sajtonyilatkozata"
    r"|nyilatkozata|valasza|felszolalasa|evertekelo)"
)


def _paths() -> list[tuple[str, str]]:
    seen: dict[str, str] = {}
    for line in CDX.read_text().splitlines():
        url, ts = line.split()
        slug = url.split("?")[0].rstrip("/").partition(SITE)[2]
        if re.match(KINDS, slug) and "/" not in slug:
            seen.setdefault(slug, ts)
    return list(seen.items())


def _row(item: tuple[str, str]) -> dict:
    slug, ts = item
    page = _get(f"https://web.archive.org/web/{ts}id_/https://{SITE}{slug}/")
    m = re.search(r'article:published_time" content="(\d{4}-\d{2}-\d{2})', page)
    # the pre-2020 template has a Hungarian date in a lead div instead
    old = re.search(r'<div id="post_lead">[^<]*?(\d{4})\. (\w+) (\d{1,2})[.-]', page)
    date = m[1] if m else ""
    if not date and old and old[2] in HU_MONTHS:
        date = f"{old[1]}-{HU_MONTHS.index(old[2]) + 1:02d}-{int(old[3]):02d}"
    # the site's menu and footer sit in <p> tags too
    paras = [p for p in _text(page).split("\n\n") if "Nyitólap" not in p and "function(" not in p]
    text = "\n\n".join(paras)
    return {"slug": slug, "date": date, "chars": len(text), "text": text}


def main() -> None:
    """Fetch frame pages not yet in out/hu_frame.jsonl, up to the cap, and append their date and text."""
    done = {json.loads(line)["slug"] for line in FRAME.read_text().splitlines()} if FRAME.exists() else set()
    todo = [s for s in _paths() if s[0] not in done]
    todo = todo[: int(sys.argv[1])] if len(sys.argv) > 1 else todo
    print(f"{len(done)} in frame, {len(todo)} to fetch", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=4) as ex, FRAME.open("a") as f:
        for row in ex.map(_row, todo):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    rows = [json.loads(line) for line in FRAME.read_text().splitlines()]
    print(f"✅ {len(rows)} pages, {sum(bool(r['date']) for r in rows)} dated", file=sys.stderr)


if __name__ == "__main__":
    main()
