"""Index Putin transcripts dated 2018 to 2025 from Wayback captures of en.kremlin.ru's transcript list pages, since
the live site stopped answering on 2026-11-19. Captures are read in seeded order, resumably, until a run of them adds
almost nothing; the union (slug, date, title) goes to out/putin_index.jsonl. Arguments: [CAP],
CAP bounding the captures read in all runs"""

import html
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hijacked_victimhood.census.orban_pilot import SEED
from hijacked_victimhood.sources.orban_english_frame import _get
from hijacked_victimhood.sources.putin_index import FIRST, INDEX, LAST, ROW

CDX = (
    "https://web.archive.org/cdx/search/cdx?url=en.kremlin.ru/events/president/transcripts/page/*"
    "&fl=original,timestamp&filter=statuscode:200&collapse=digest"
)
SEEN = Path("out/putin_captures.jsonl")
BATCH, STOP_GAIN = 100, 10  # stop once a batch of captures adds fewer new transcripts than this


def main() -> None:
    """Read captures batch by batch, appending each one's in-window rows, until the gain dies out."""
    caps = sorted(tuple(line.split()) for line in _get(CDX).splitlines() if line.strip())
    if not caps:
        raise SystemExit("❌ the Wayback CDX listing came back empty")
    random.Random(SEED).shuffle(caps)
    done = [json.loads(line) for line in SEEN.read_text().splitlines()] if SEEN.exists() else []
    slugs = {r["slug"] for d in done for r in d["rows"]}
    print(f"{len(caps)} list captures, {len(done)} read, {len(slugs)} transcripts", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=2) as ex, SEEN.open("a") as f:
        for start in range(len(done), min(len(caps), int(sys.argv[1]) if len(sys.argv) > 1 else len(caps)), BATCH):
            batch = caps[start : start + BATCH]
            before = len(slugs)
            for cap, page in zip(
                batch, ex.map(lambda c: _get(f"https://web.archive.org/web/{c[1]}id_/{c[0]}"), batch), strict=True
            ):
                rows = [
                    {"slug": s, "date": d, "title": html.unescape(t).strip()}
                    for s, t, d in ROW.findall(page)
                    if FIRST <= d <= LAST
                ]
                f.write(json.dumps({"cap": cap, "rows": rows}, ensure_ascii=False) + "\n")
                f.flush()
                slugs |= {r["slug"] for r in rows}
            print(f"{start + len(batch)} read: {len(slugs)} transcripts (+{len(slugs) - before})", file=sys.stderr)
            if len(slugs) - before < STOP_GAIN:
                break
    rows = {r["slug"]: r for d in map(json.loads, SEEN.read_text().splitlines()) for r in d["rows"]}
    INDEX.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in sorted(rows.values(), key=lambda r: (r["date"], r["slug"]))
        )
    )
    print(f"✅ {len(rows)} transcripts", file=sys.stderr)


if __name__ == "__main__":
    main()
