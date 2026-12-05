"""List every ANNO document matching a term in a date range (10 per page, 3 s apart); writes JSON rows."""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://anno.onb.ac.at/anno-suche/rest/search/complex"
term, d0, d1, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])


def page(start):
    """Return one ANNO results page from START, retrying three times."""
    url = API + "?" + urllib.parse.urlencode({"text": term, "dateFrom": d0, "dateTo": d1, "from": start})
    req = urllib.request.Request(url, headers={"User-Agent": "research-probe (slow)"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except Exception as e:
            print("retry", start, e, flush=True)
            time.sleep(20)
    raise SystemExit(f"failed at {start}")


t0 = time.time()
first = page(1)
total = first["totalHits"]
rows = {}


def add(res):
    """Record the page's documents by id."""
    for x in res["documents"]:
        rows[x["docId"]] = {
            "doc": x["docId"],
            "date": (x["uid"].get("annoDate") or {}).get("date") or json.dumps(x["uid"]),
            "title": x["displayTitle"],
            "acr": x["uid"]["acronym"],
            "places": x.get("places", []),
            "hits": x.get("totalHitsInDoc"),
            "type": x.get("type"),
        }


add(first)
start = 11
while start <= total:
    time.sleep(3)
    add(page(start))
    start += 10
    print(start, len(rows), flush=True)
out.write_text(
    json.dumps(
        {
            "term": term,
            "from": d0,
            "to": d1,
            "totalHits": total,
            "fetched": len(rows),
            "seconds": round(time.time() - t0),
            "rows": sorted(rows.values(), key=lambda r: str(r["date"])),
        },
        ensure_ascii=False,
        indent=0,
    )
)
print("done", total, len(rows))
