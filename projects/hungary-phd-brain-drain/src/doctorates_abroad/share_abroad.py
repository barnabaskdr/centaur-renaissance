"""Raw share of ORCID-listed Hungarian doctorates whose latest employer is abroad, by five-year degree band.
Reads orcid_harvest.py's JSONL; the doctorate and latest-employer rules are frozen in probe.md before this ran.
Arguments: none   (from the probe folder)"""

import json
import math
import re
from pathlib import Path

ROWS = Path("out/activities.jsonl")
DOCTORATE = re.compile(r"\bph\.?\s?d\b|\bdphil\b|doctor of philosophy|doktori|\bdla\b|doctor of liberal arts|\bcsc\b|"
                       r"candidate of sciences?", re.I)  # fmt: skip
NOT_YET = re.compile(r"student|hallgató|(ph\.?\s?d\.?|doctoral)\s+candidate|in progress|ongoing", re.I)
BANDS = [(y, y + 4) for y in range(2000, 2025, 5)]
# Eurostat ISCED 6 (educ_grad5, 1998–2012) and ISCED 8 (educ_uoe_grad01, 2013–) graduates, Hungary, all fields.
NATIONAL = {2000: 717, 2001: 793, 2002: 983, 2003: 1067, 2004: 893, 2005: 1069, 2006: 1012, 2007: 1059, 2008: 1141,
            2009: 1376, 2010: 1275, 2011: 1234, 2012: 1242, 2013: 1069, 2014: 1154, 2015: 1206, 2016: 1255,
            2017: 1177, 2018: 1287, 2019: 1271, 2020: 1221, 2021: 1509, 2022: 1682, 2023: 1734, 2024: 2050}  # fmt: skip


def degree_year(edu: list[dict]) -> int | None:
    """The earliest end year of a Hungarian doctorate the record lists, or None."""
    years = [
        int(e["end"])
        for e in edu
        if e["country"] == "HU" and DOCTORATE.search(e["role"]) and not NOT_YET.search(e["role"])
        and str(e["end"]).isdigit() and 1950 <= int(e["end"]) <= 2025
    ]  # fmt: skip
    return min(years) if years else None


def latest_country(emp: list[dict]) -> str | None:
    """Country of the employment with the latest start year, a current one winning a tie; None if none listed."""
    if not emp:
        return None
    return max(emp, key=lambda e: (int(e["start"]) if str(e["start"]).isdigit() else 0, e["end"] == ""))["country"]


def wilson(k: int, *, n: int) -> tuple[float, float]:
    """Wilson 95% interval for k successes in n trials."""
    if not n:
        return (math.nan, math.nan)
    p, z = k / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n))


def main() -> None:
    """Print the raw share abroad by five-year degree band."""
    people = []
    for line in ROWS.read_text().splitlines():
        r = json.loads(line)
        year = degree_year(r["edu"])
        if year is not None:
            people.append((year, latest_country(r["emp"] or [])))
    print(f"records with a dated Hungarian doctorate: {len(people)}")
    in_span = [p for p in people if 2000 <= p[0] <= 2024]
    nat_total = sum(NATIONAL.values())
    print(f"degree years 2000–2024: {len(in_span)}; with an employer: {sum(c is not None for _, c in in_span)}")
    print("band       orcid  share  national  share  ratio  employed  abroad  share  95% CI")
    worst = 1.0
    for lo, hi in [*BANDS, (2000, 2024)]:
        band = [c for y, c in in_span if lo <= y <= hi]
        nat = sum(v for y, v in NATIONAL.items() if lo <= y <= hi)
        o_sh, n_sh = len(band) / len(in_span), nat / nat_total
        ratio = o_sh / n_sh
        if (lo, hi) != (2000, 2024):
            worst = max(worst, ratio, 1 / ratio if ratio else math.inf)
        emp = [c for c in band if c is not None]
        k = sum(c != "HU" for c in emp)
        a, b = wilson(k, n=len(emp))
        print(
            f"{lo}–{hi}  {len(band):5}  {o_sh:5.1%}  {nat:8}  {n_sh:5.1%}  {ratio:5.2f}  {len(emp):8}  {k:6}  "
            f"{k / len(emp) if emp else math.nan:5.1%}  {a:.1%}–{b:.1%}"
        )
    print(f"largest band departure: x{worst:.2f}; stop rule: fewer than 1,000 dated doctorates or a departure over x3")
    print("verdict:", "stop" if len(people) < 1000 or worst > 3 else "continue")


if __name__ == "__main__":
    main()
