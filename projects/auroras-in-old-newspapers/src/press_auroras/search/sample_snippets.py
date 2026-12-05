"""Draw a seeded random sample of documents from an anno_documents.py JSON and fetch their OCR snippets (4 s apart)."""

import html
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

src, n, term, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
rows = json.loads(src.read_text())["rows"]
random.seed(20261020)
pick = random.sample(rows, min(n, len(rows)))


def clean(t):
    """Return the text with tags stripped, entities decoded and whitespace collapsed."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t))).strip()


res = []
for r in pick:
    url = "https://anno.onb.ac.at/anno-suche/rest/search/snippet?" + urllib.parse.urlencode(
        {"documentId": r["doc"], "query": term}
    )
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "research-probe (slow)"}), timeout=90
        ) as f:
            sn = json.load(f)
        texts = [clean(s["text"]) for p in sn.get("snippetPages", []) for s in p["snippets"]]
    except Exception as e:
        texts = ["ERROR " + str(e)]
    res.append({**r, "snippets": texts[:3]})
    print(r["date"], r["doc"], len(texts), flush=True)
    time.sleep(4)
out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
