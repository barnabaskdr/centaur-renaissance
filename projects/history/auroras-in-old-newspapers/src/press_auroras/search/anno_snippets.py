"""Fetch ANNO OCR snippets for every 'Nordlicht*' document on the dates given as arguments (4 s between calls); writes
JSON."""

import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
BASE = "https://anno.onb.ac.at/anno-suche/rest/search/"
TERM = "Nordlicht*"


def get(path, **params):
    """Return the JSON of one ANNO REST call, then wait 4 s."""
    url = BASE + path + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "research-probe (slow)"}), timeout=90
    ) as r:
        time.sleep(4)
        return json.load(r)


def clean(t):
    """Return the text with tags stripped, entities decoded and whitespace collapsed."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t))).strip()


docs = []
for d in sys.argv[2:]:
    start = 1
    while True:
        res = get("complex", text=TERM, dateFrom=d, dateTo=d, **{"from": start})
        docs += [(d, x["docId"], x["displayTitle"], x.get("places", [])) for x in res["documents"]]
        if res["lastHit"] >= res["totalHits"] or not res["documents"]:
            break
        start = res["lastHit"] + 1
rows = []
for d, doc, title, places in docs:
    sn = get("snippet", documentId=doc, query=TERM)
    texts = [clean(s["text"]) for p in sn.get("snippetPages", []) for s in p["snippets"]]
    rows.append({"date": d, "doc": doc, "title": title, "places": places, "snippets": texts})
    print(d, doc, len(texts), flush=True)
OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
