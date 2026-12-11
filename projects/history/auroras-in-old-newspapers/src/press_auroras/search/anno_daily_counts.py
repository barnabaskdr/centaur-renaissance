"""Per-day ANNO complex-search hit counts (documents) for aurora words around five storms; 4 s between calls."""

import datetime as dt
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
API = "https://anno.onb.ac.at/anno-suche/rest/search/complex"
STORMS = {"1859": "1859-09-02", "1872": "1872-02-04", "1882": "1882-11-17", "1903": "1903-10-31", "1921": "1921-05-14"}
TERM = "Nordlicht*"


def q(text, *, d0, d1):
    """Return the ANNO search response for TEXT between two dates."""
    url = API + "?" + urllib.parse.urlencode({"text": text, "dateFrom": d0, "dateTo": d1, "from": 1})
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "research-probe (slow)"}), timeout=90
    ) as r:
        return json.load(r)


rows = []
for name, peak in STORMS.items():
    p = dt.date.fromisoformat(peak)
    for k in range(-3, 13):
        d = (p + dt.timedelta(days=k)).isoformat()
        res = q(TERM, d0=d, d1=d)
        titles = [x["displayTitle"] for x in res.get("documents", [])]
        rows.append({"storm": name, "date": d, "offset": k, "docs": res["totalHits"], "titles": titles})
        print(name, d, k, res["totalHits"], flush=True)
        time.sleep(4)
OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
