"""Read death date and cause from each HPDT record that hpdt_deaths.py listed as dying in 1872 or 1873.
Resumable: records already in OUT_TSV are skipped, and a run stops after its time budget so each stays under an hour.
Cells are kept only when they validate as short plain text; anything else is written as `?`.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.registers.hpdt_causes DEATHS_TSV OUT_TSV
"""

import csv
import os
import re
import sys
import time
from html import unescape

from httpx import Client

RECORD = "https://hpdt.ro/tlooks/{}"
BUDGET_S = 50 * 60
FIELDS = (
    "Residence",
    "Julian Calendar",
    "Death Date",
    "Burial Date",
    "Cause of Death",
)  # Orthodox registers may be Julian
CELL = re.compile(r"^[\w .,'()?/-]{0,80}$")
DATE = re.compile(r"^\d{1,2}/\d{1,2}/1[78]\d\d$")


def _fields(html: str) -> list[str]:
    text = unescape(re.sub(r"<[^>]+>", "\n", html))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out = []
    for name in FIELDS:
        value = lines[lines.index(name) + 1] if name in lines[:-1] else ""
        value = "" if value in FIELDS else value
        ok = DATE.match(value) if "Date" in name else CELL.match(value)
        out.append(value if ok or not value else "?")
    return out


def main() -> None:
    """Fetch the next records within the time budget and append them to OUT_TSV."""
    deaths, out = sys.argv[1:3]
    with open(deaths, newline="") as fh:
        todo = [
            (r["record"], r["location"])
            for r in csv.DictReader(fh, delimiter="\t")
            if r["death_year"] in ("1872", "1873")
        ]
    done: set[str] = set()
    if os.path.exists(out):
        with open(out, newline="") as fh:
            done = {r["record"] for r in csv.DictReader(fh, delimiter="\t")}
    start, fetched = time.monotonic(), 0
    with open(out, "a", newline="") as fh, Client(timeout=60) as client:
        w = csv.writer(fh, delimiter="\t")
        if not done:
            w.writerow(("record", "location", *(f.lower().replace(" ", "_") for f in FIELDS)))
        for record, location in todo:
            if record in done:
                continue
            if time.monotonic() - start > BUDGET_S:
                break
            w.writerow((record, location, *_fields(client.get(RECORD.format(record)).text)))
            fh.flush()
            fetched += 1
            time.sleep(1)
    print(f"fetched {fetched}; done {len(done) + fetched} of {len(todo)}")


if __name__ == "__main__":
    main()
