"""Compare hand-read press onset dates with each locality's first second-wave register death, per docs/press_rule.md.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.registers.press_compare CAUSES_TSV PRESS_TSV
(PRESS_TSV columns: place, name_1873, grade, press_date, source).
"""

import csv
import statistics
import sys
from datetime import date, timedelta

from cholera_diffusion.registers.hpdt_cholera import CHOLERA

WAVE_START = date(1873, 5, 1)
AGREE_DAYS = 7
PASS_PLACES = 9
MERGED = {"Ocna Mures": "Ocna Mureș"}


def first_deaths(path: str) -> dict[str, date]:
    """First cholera death per merged place on or after WAVE_START."""
    first: dict[str, date] = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if not CHOLERA.search(r["cause_of_death"]) or r["death_date"] in ("", "?"):
                continue
            d, m, y = (int(x) for x in r["death_date"].split("/"))
            when = date(y, m, d) + timedelta(days=12 if r["julian_calendar"] == "yes" else 0)
            place = MERGED.get(r["location"], r["location"])
            if when >= WAVE_START and (place not in first or when < first[place]):
                first[place] = when
    return first


def main() -> None:
    """Print each place's press and register dates, then the rule's counts."""
    register = first_deaths(sys.argv[1])
    with open(sys.argv[2], newline="") as fh:
        press = {r["place"]: r for r in csv.DictReader(fh, delimiter="\t")}
    print(f"places {len(register)}")
    gaps = []
    for place, death in sorted(register.items(), key=lambda kv: kv[1]):
        row = press.get(place)
        if row is None or not row["grade"]:
            print(f"  {place}: register {death}, press none")
            continue
        gap = (date.fromisoformat(row["press_date"]) - death).days
        print(f"  {place} ({row['name_1873']}): register {death}, press {row['press_date']} {row['grade']}, gap {gap}")
        if row["grade"] in ("A", "B"):
            gaps.append(gap)
    agree = sum(abs(g) <= AGREE_DAYS for g in gaps)
    print(f"A or B places {len(gaps)}; grade C places {sum(r['grade'] == 'C' for r in press.values())}")
    print(f"median A/B gap {statistics.median(gaps) if gaps else 'none'}; agreeing within {AGREE_DAYS} days {agree}")
    print("rule: " + ("pass" if len(gaps) >= PASS_PLACES and agree * 2 >= len(gaps) else "fail"))


if __name__ == "__main__":
    main()
