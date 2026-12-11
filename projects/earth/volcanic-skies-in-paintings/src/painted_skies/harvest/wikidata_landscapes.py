"""Write a CSV (p, img, y) of Wikidata landscape paintings with a Commons image, by earliest inception year in a range.
Arguments: FIRST LAST OUT.csv"""

import csv
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path

UA = "centaur-renaissance-research/0.1 (research probe)"
QUERY = """SELECT ?p (SAMPLE(?img) AS ?img) (MIN(YEAR(?d)) AS ?y) WHERE {
  ?p wdt:P31 wd:Q3305213; wdt:P136 wd:Q191163; wdt:P18 ?img; wdt:P571 ?d.
} GROUP BY ?p HAVING (MIN(YEAR(?d)) >= %d && MIN(YEAR(?d)) <= %d)"""


def main(first: int, *, last: int, out: str) -> None:
    """Write the landscapes with a Commons image whose earliest inception falls in the range."""
    url = "https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(QUERY % (first, last))
    r = subprocess.run(["curl", "-sf", "-A", UA, "--max-time", "90", url], capture_output=True, check=True)
    rows = json.loads(r.stdout)["results"]["bindings"]
    with Path(out).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p", "img", "y"])
        for b in sorted(rows, key=lambda b: b["p"]["value"]):
            y = b["y"]["value"]
            if y.lstrip("-").isdigit():
                w.writerow([b["p"]["value"], b["img"]["value"], y])
    print(f"✅ {len(rows)} landscapes {first}–{last} into {out}")


if __name__ == "__main__":
    main(first=int(sys.argv[1]), last=int(sys.argv[2]), out=sys.argv[3])
