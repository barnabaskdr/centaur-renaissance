"""Try Arcanum ADT public search with a JSON list parameter; print hit count and applied filters."""

import base64
import json
import re
import sys
import time
import urllib.request

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"


def run(obj):
    """Print the hit count and applied filters of one Arcanum search list."""
    lst = base64.b64encode(json.dumps(obj).encode()).decode()
    req = urllib.request.Request("https://adt.arcanum.com/hu/search/results/?list=" + lst, headers={"User-Agent": UA})
    html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
    m = re.search(r"([\d  ]+) találat", html)
    info = re.search(r'<script id="js-var-searchinfo" type="application/json">(.*?)</script>', html, re.S)
    hs = json.loads(info.group(1))["hitset"] if info else None
    return (m.group(1).strip() if m else None), hs, html


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n, hs, _ = run(json.loads(arg))
        print(n, json.dumps(hs, ensure_ascii=False))
        time.sleep(4)
