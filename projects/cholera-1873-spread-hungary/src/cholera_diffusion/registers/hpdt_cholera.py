"""Print each locality's first and last register-dated cholera death from hpdt_causes.py's output so far.
Registers name the disease in their own language; Julian-calendar dates are shifted 12 days to Gregorian.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.registers.hpdt_cholera CAUSES_TSV
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta

CHOLERA = re.compile(r"chol|colera|kolera|holera|epemirigy", flags=re.I)


def main() -> None:
    """Print record counts, then per locality the cholera deaths and their first and last dates."""
    with open(sys.argv[1], newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    seen = Counter(r["location"] for r in rows)
    dates: dict[str, list[date]] = defaultdict(list)
    for r in rows:
        if not CHOLERA.search(r["cause_of_death"]) or r["death_date"] in ("", "?"):
            continue
        d, m, y = (int(x) for x in r["death_date"].split("/"))
        dates[r["location"]].append(date(y, m, d) + timedelta(days=12 if r["julian_calendar"] == "yes" else 0))
    print(f"records read {len(rows)}; cholera deaths {sum(len(v) for v in dates.values())}")
    for place in sorted(seen):
        ds = sorted(dates[place])
        span = f"{ds[0]} to {ds[-1]}" if ds else "none"
        print(f"  {place}: {seen[place]} records, {len(ds)} cholera, {span}")


if __name__ == "__main__":
    main()
