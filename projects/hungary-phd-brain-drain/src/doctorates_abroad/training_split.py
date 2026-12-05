"""Share abroad split by pre-doctoral training (Hungary, abroad, unlisted) and reweighted to national band counts.
Reads orcid_harvest.py's JSONL with share_abroad.py's frozen doctorate and latest-employer rules; this split's rules
are frozen in probe.md before it ran.
Arguments: none   (from the probe folder)"""

import json
import random

from doctorates_abroad.share_abroad import BANDS, DOCTORATE, NATIONAL, ROWS, degree_year, latest_country, wilson

RESAMPLES, SEED = 2000, 0


def training(edu: list[dict], *, year: int) -> str:
    """HU, ABROAD or NONE: where the record's non-doctoral education ending by the degree year took place."""
    pre = [
        e["country"]
        for e in edu
        if not DOCTORATE.search(e["role"])
        and ((str(e["end"]).isdigit() and int(e["end"]) <= year) or (not str(e["end"]).isdigit() and str(e["start"]).isdigit() and int(e["start"]) < year))
    ]  # fmt: skip
    return "HU" if "HU" in pre else ("ABROAD" if pre else "NONE")


def weighted(people: list[tuple[int, bool]]) -> float:
    """Share abroad reweighted to the national doctorate counts per degree band."""
    nat_total = sum(NATIONAL.values())
    total = 0.0
    for lo, hi in BANDS:
        band = [a for y, a in people if lo <= y <= hi]
        total += (sum(band) / len(band)) * sum(v for y, v in NATIONAL.items() if lo <= y <= hi) / nat_total
    return total


def boot(people: list[tuple[int, bool]]) -> tuple[float, float]:
    """Seeded within-band bootstrap 95% interval of the reweighted share."""
    rng = random.Random(SEED)
    by_band = [[p for p in people if lo <= p[0] <= hi] for lo, hi in BANDS]
    draws = sorted(weighted([rng.choice(b) for b in by_band for _ in b]) for _ in range(RESAMPLES))
    return draws[int(0.025 * RESAMPLES)], draws[int(0.975 * RESAMPLES) - 1]


def main() -> None:
    """Print the share abroad by pre-doctoral training group, raw and reweighted."""
    groups: dict[str, list[tuple[int, bool]]] = {"HU": [], "ABROAD": [], "NONE": [], "ALL": []}
    for line in ROWS.read_text().splitlines():
        r = json.loads(line)
        year = degree_year(r["edu"])
        country = latest_country(r["emp"] or [])
        if year is None or not 2000 <= year <= 2024 or country is None:
            continue
        p = (year, country != "HU")
        groups[training(r["edu"], year=year)].append(p)
        groups["ALL"].append(p)
    for name, people in groups.items():
        print(f"\n{name}: {len(people)} with an employer")
        for lo, hi in BANDS:
            band = [a for y, a in people if lo <= y <= hi]
            k, n = sum(band), len(band)
            a, b = wilson(k, n=n)
            print(f"  {lo}–{hi}  {n:5}  {k:5}  {k / n if n else float('nan'):6.1%}  {a:.1%}–{b:.1%}")
        k = sum(a for _, a in people)
        if all(any(lo <= y <= hi for y, _ in people) for lo, hi in BANDS):
            lo95, hi95 = boot(people)
            print(f"  raw {k / len(people):.1%}; reweighted {weighted(people):.1%} ({lo95:.1%}–{hi95:.1%})")


if __name__ == "__main__":
    main()
