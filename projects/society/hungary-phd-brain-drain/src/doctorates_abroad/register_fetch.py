"""Read the national doctoral register's defence pages (doktori.hu/doktori-vedesek/<id>/) by id, politely and resumably.
Each page's labelled cells go as JSON into a SQLite cache under dl/ (names of living people never enter git); a 404 is
stored as empty. robots.txt allows every agent (ai-train=no only); a 403 or 429 stops the run, never retried around.
Arguments: FIRST LAST   (ids, inclusive; from the probe folder)"""

import html
import json
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from httpx import Client
from probe_common.net import client

DB = Path("dl") / "register.sqlite"
URL = "https://doktori.hu/doktori-vedesek/{id}/"
WORKERS = 2
PAUSE_S = 1.0  # per worker between requests: about two pages a second in all
CELL = re.compile(r'<div class="cell" data-title="([^"]+)">(.*?)</div>\s*</div>', re.S)
PERSON = re.compile(r"/doktori-kepzes/szemelyek/(\d+)/")
MTMT = re.compile(r"sel=authors(\d+)")


class Refused(Exception):
    """The site answered 403 or 429."""


def _text(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " | ", raw))).strip(" |")


def _parse(page: str) -> dict[str, object]:
    row: dict[str, object] = {}
    for label, body in CELL.findall(page):
        row[label] = re.sub(r"(\s*\|\s*)+", " | ", _text(body))
        if label == "doktorjelölt" and (m := PERSON.search(body)):
            row["person_id"] = int(m.group(1))
        if m := MTMT.search(body):
            row["mtmt_author"] = int(m.group(1))
    return row


def _fetch(*, http: Client, rid: int) -> tuple[int, str]:
    for wait in (5, 30, 120):
        r = http.get(URL.format(id=rid))
        if r.status_code in (403, 429):
            raise Refused(f"{r.status_code} on {rid}")
        if r.status_code == 404:
            return rid, "{}"
        if r.status_code == 200:
            time.sleep(PAUSE_S)
            return rid, json.dumps(_parse(r.text), ensure_ascii=False)
        print(f"⚠️ {rid}: HTTP {r.status_code}; retry in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"{rid}: no answer after retries")


def main() -> None:
    """Fetch every id in the range not yet cached."""
    first, last = int(sys.argv[1]), int(sys.argv[2])
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    db.execute("CREATE TABLE IF NOT EXISTS defence (id INTEGER PRIMARY KEY, row TEXT NOT NULL)")
    done = {i for (i,) in db.execute("SELECT id FROM defence WHERE id BETWEEN ? AND ?", (first, last))}
    todo = [i for i in range(first, last + 1) if i not in done]
    print(f"step: {len(done)} cached, {len(todo)} to fetch", flush=True)
    with client(timeout=60) as http, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for n, (rid, row) in enumerate(pool.map(lambda i: _fetch(http=http, rid=i), todo), start=1):
            db.execute("INSERT OR REPLACE INTO defence VALUES (?, ?)", (rid, row))
            if n % 200 == 0:
                db.commit()
                print(f"step: {n}/{len(todo)} (id {rid})", flush=True)
    db.commit()
    print(f"✅ {len(todo)} fetched", flush=True)


if __name__ == "__main__":
    main()
