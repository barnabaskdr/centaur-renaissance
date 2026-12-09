"""Replace the empty Orbán sample item and add Trump's Mount Rushmore address (DT14).
Arguments: ROOT   (the probe folder)"""

import json
import sys
from pathlib import Path

from hijacked_victimhood.sources import fetch_sample as _fetch

get, text_of, wayback = _fetch.get, _fetch.text_of, _fetch.wayback

ROOT = Path(sys.argv[1])
items = [
    (
        5,
        "orban",
        "random",
        "https://abouthungary.hu/speeches-and-remarks/speech-by-prime-minister-viktor-orban-at-a-conference-organised-to-evaluate-hungarys-eu-presidency",
    ),
    (
        20,
        "trump",
        "DT14",
        "https://www.presidency.ucsb.edu/documents/remarks-independence-day-celebration-the-mount-rushmore-national-memorial-keystone-south",
    ),
]
rows = json.loads((ROOT / "out" / "sample.json").read_text())
rows = [r for r in rows if r["i"] != 5]
for i, leader, label, url in items:
    page = wayback(url.removeprefix("https://")) if leader == "orban" else get(url)
    txt = text_of(page)
    (ROOT / "out" / "texts" / f"{i:02d}-{leader}.txt").write_text(f"{url}\n\n{txt}")
    rows.append({"i": i, "leader": leader, "label": label, "url": url, "chars": len(txt)})
    print(i, leader, label, len(txt))
(ROOT / "out" / "sample.json").write_text(json.dumps(sorted(rows, key=lambda r: r["i"]), indent=1))
