"""Page through Arcanum ADT public search results (100 per page, 5 s apart); parse title, place, date, snippet."""

import base64
import html as H
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
MONTHS = [
    "január",
    "február",
    "március",
    "április",
    "május",
    "június",
    "július",
    "augusztus",
    "szeptember",
    "október",
    "november",
    "december",
]
obj, out = json.loads(sys.argv[1]), Path(sys.argv[2])
lst = base64.b64encode(json.dumps(obj).encode()).decode()


def text(s):
    """Return the text with tags stripped, entities decoded and whitespace collapsed."""
    return re.sub(r"\s+", " ", H.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


rows, page, total = [], 1, None
while True:
    url = f"https://adt.arcanum.com/hu/search/results/?list={lst}&per_page=100&page={page}"
    page_html = (
        urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=90).read().decode()
    )
    if total is None:
        m = re.search(r"([\d  ]+) találat", text(page_html))
        total = int(re.sub(r"\D", "", m.group(1))) if m else 0
    blocks = re.findall(r'<li class="list-group-item[^"]*result.*?</li>', page_html, re.S)
    for b in blocks:
        view = re.search(r'href="/hu/view/([^/?"]+)/\?[^"]*pg=(\d+)', b)
        title = re.search(r"<h5>.*?<a [^>]*>(.*?)</a>", b, re.S)
        date = re.search(r"bi-calendar\"></span>\s*([^<]+)", b)
        place = re.search(r"bi-geo-alt-fill\"></span>\s*([^<]+)", b)
        snip = re.findall(r'<p style="text-align: justify;">(.*?)</p>', b, re.S)
        iso = None
        if date:
            dm = re.match(r"(\d{4})\.\s*(\w+)\s+(\d+)\.", date.group(1).strip())
            if dm and dm.group(2) in MONTHS:
                iso = f"{dm.group(1)}-{MONTHS.index(dm.group(2)) + 1:02d}-{int(dm.group(3)):02d}"
        rows.append(
            {
                "view": view.group(1) if view else None,
                "pg": view.group(2) if view else None,
                "title": text(title.group(1)) if title else None,
                "place": text(place.group(1)) if place else None,
                "date_raw": text(date.group(1)) if date else None,
                "date": iso,
                "snippet": " | ".join(text(s) for s in snip),
            }
        )
    print(page, len(blocks), len(rows), total, flush=True)
    if not blocks or len(rows) >= total:
        break
    page += 1
    time.sleep(5)
out.write_text(json.dumps({"query": obj, "total": total, "rows": rows}, ensure_ascii=False, indent=0))
