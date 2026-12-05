"""Fetch ALTO OCR for every page of one ANNO issue via ONB IIIF (3 s apart) and print lines containing a word stem."""

import re
import sys
import time
import urllib.request
from pathlib import Path

doc, stem, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
for n in range(1, 41):
    url = f"https://iiif.onb.ac.at/presentation/ANNO/{doc}/resource/{n:08d}.xml"
    try:
        with urllib.request.urlopen(url, timeout=90) as r:
            data = r.read()
    except Exception as e:
        print("stop at page", n, type(e).__name__)
        break
    (out / f"{n:08d}.xml").write_bytes(data)
    t = data.decode("utf-8", "replace")
    for line in re.findall(r"<TextLine.*?</TextLine>", t, flags=re.S):
        words = " ".join(re.findall(r'CONTENT="([^"]*)"', line))
        if stem.lower() in words.lower():
            print(n, words)
    time.sleep(3)
