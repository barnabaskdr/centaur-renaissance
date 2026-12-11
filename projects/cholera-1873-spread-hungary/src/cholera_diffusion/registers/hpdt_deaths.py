"""Count the Historical Population Database of Transylvania's public 1872-73 death records per present-day locality.
Walks the site's paged death list (`death_page`) at one request a second; cells are validated as short plain text.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.registers.hpdt_deaths OUT_TSV
"""

import csv
import re
import sys
import time
from collections import Counter
from html import unescape

from httpx import Client

LIST = "https://hpdt.ro/tlooks"
QUERY = {"q[year_start]": "1872", "q[year_end]": "1873"}
CELL = re.compile(r"^[\w .,'()?/-]{0,60}$")  # the site writes unreadable cells as missing/illegible
COLS = (
    "record",
    "first",
    "last",
    "mother_first",
    "mother_last",
    "father_first",
    "father_last",
    "residence",
    "burial",
    "location",
    "death_year",
    "burial_year",
    "birth_year",
)


def _death_rows(html: str) -> list[list[str]]:
    pane = html[html.index('id="deaths-pane"') :]
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", pane, flags=re.S):
        cells = [unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        record = re.search(r'href="/tlooks/(\d+)"', tr)
        if record and len(cells) == len(COLS):
            rows.append([record.group(1), *cells[1:]])
    return rows


def main() -> None:
    """Write one row per listed death and print the record and locality counts."""
    out = sys.argv[1]
    seen: list[list[str]] = []
    with Client(timeout=30) as client:
        page = 1
        while True:
            rows = _death_rows(client.get(LIST, params={**QUERY, "death_page": str(page)}).text)
            if not rows or (seen and rows == seen[-len(rows) :]):
                break
            seen.extend(rows)
            page += 1
            time.sleep(1)
    bad = [r for r in seen if not all(CELL.match(c) for c in r)]
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(COLS)
        w.writerows(r for r in seen if r not in bad)
    places = Counter((r[9], r[10]) for r in seen if r not in bad)
    print(f"pages {page - 1}, death records {len(seen)}, rows with a rejected cell {len(bad)}")
    print(f"present-day localities {len({p for p, _ in places})}")
    for (place, year), n in sorted(places.items(), key=lambda kv: -kv[1])[:30]:
        print(f"  {place} {year}: {n}")


if __name__ == "__main__":
    main()
