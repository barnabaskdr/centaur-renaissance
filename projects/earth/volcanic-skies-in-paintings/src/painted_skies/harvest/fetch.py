"""Fetch Commons images listed in a Wikidata CSV (columns p, img, y) as 500 px thumbnails into dl/<name>/, resumably.
Commons rate-limits bursts (HTTP 429), so requests are spaced and a 429 backs off exponentially. Thumbnails come
through curl: on 2026-11-23 the upload host answered httpx only 429 and curl 200, same User-Agent.
Arguments: CSV NAME"""

import csv
import hashlib
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from probe_common import containers

UA = {"User-Agent": "centaur-renaissance-research/0.1 (research probe)"}
WIDTH = 500  # a standard Commons thumbnail step (non-standard widths are throttled harder); enough for sky colour
GAP_S = 0.1  # 120 fetches at 0.1-0.5 s gaps drew no 429 on 2026-11-24; a 429 still backs off


def get(url: str) -> bytes:
    """Fetch a URL through curl, backing off on HTTP 429."""
    wait = 60.0
    for _ in range(4):
        r = subprocess.run(
            ["curl", "-sL", "-A", UA["User-Agent"], "-w", "%{http_code}", "-o", "-", url],
            capture_output=True,
            check=True,
        )
        body, code = r.stdout[:-3], int(r.stdout[-3:])
        if code != 429:
            if code != 200:
                raise RuntimeError(f"HTTP {code}")
            return body
        print(f"  429, waiting {wait:.0f} s", flush=True)
        time.sleep(wait)
        wait *= 2
    raise RuntimeError(f"still rate-limited: {url}")


def thumb_url(name: str) -> str:
    """Return a Commons file's thumbnail URL, from the upload host's md5-sharded path (no API call)."""
    f = name.replace(" ", "_")
    h = hashlib.md5(f.encode()).hexdigest()
    q = urllib.parse.quote(f)
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{h[0]}/{h[:2]}/{q}/{WIDTH}px-{q}"


def main(csv_path: str, *, name: str) -> None:
    """Fetch every listed image's thumbnail into dl/<name>/, skipping ones already there."""
    rows = list(csv.DictReader(Path(csv_path).read_text().splitlines()))
    want = {r["p"].rsplit("/", 1)[1]: urllib.parse.unquote(r["img"].rsplit("/", 1)[1]) for r in rows}
    out = Path(__file__).resolve().parents[3] / "dl" / name
    out.mkdir(parents=True, exist_ok=True)
    held = frozenset(containers.names(out, "*.jpg"))
    todo = {q: f for q, f in want.items() if f"{q}.jpg" not in held}
    print(f"{len(want)} paintings, {len(todo)} to fetch", flush=True)
    for q, f in todo.items():
        try:
            (out / f"{q}.jpg").write_bytes(get(url=thumb_url(name=f)))
        except RuntimeError as e:
            print(f"  {q}: {e} for {f}")
            continue
        print(f"  {q} ok", flush=True)
        time.sleep(GAP_S)
    print(f"✅ {len(containers.names(out, '*.jpg'))} of {len(want)} in {out}")


if __name__ == "__main__":
    main(csv_path=sys.argv[1], name=sys.argv[2])
