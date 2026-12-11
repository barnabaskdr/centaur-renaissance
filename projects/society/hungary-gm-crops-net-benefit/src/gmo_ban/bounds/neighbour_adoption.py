"""Test whether MON 810 growers in Czechia, Slovakia and Romania planted on areas the model says can pay, from the
official yearly grower counts and areas in out/neighbour_adoption.csv (probe.md, frozen 2026-12-10g). Bt area per
grower is at least that grower's largest Bt field, so it bounds the field size from above. Usage: lab.py run
hungary-gm-crops-net-benefit gmo_ban.bounds.neighbour_adoption"""

import csv
import re
from pathlib import Path

from gmo_ban.bounds.farm_size_bound import area_at

CSV = Path("out/neighbour_adoption.csv")
COUNTRIES = ("CZ", "SK", "RO")
MIN_ROWS = 5
CONSISTENT_SHARE = 0.8


def rows() -> list[tuple[str, int, int, float]]:
    """Return validated (country, year, growers, area ha) rows."""
    out = []
    with CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            country, year, growers, area = r["country"], r["year"], r["growers"], r["area_ha"]
            if country not in COUNTRIES or not re.fullmatch(r"(199[89]|20[01]\d)", year):
                raise SystemExit(f"bad country or year: {country!r} {year!r}")
            if not re.fullmatch(r"\d{1,5}", growers) or not re.fullmatch(r"\d{1,6}(\.\d+)?", area):
                raise SystemExit(f"bad growers or area: {growers!r} {area!r}")
            if int(growers) == 0 or float(area) == 0:
                continue
            out.append((country, int(year), int(growers), float(area)))
    keys = [(c, y) for c, y, _, _ in out]
    if len(keys) != len(set(keys)):
        raise SystemExit("duplicate country-year rows")
    return sorted(out)


def main() -> None:
    """Print area per grower against the break-even field sizes, and the frozen verdict."""
    data = rows()
    a1 = area_at(t=1.0, loss="central")
    print(
        f"break-even field, central loss: f* 1 {a1:.1f} ha, f* 0.34 {area_at(t=0.34, loss='central'):.1f} ha, "
        f"f* 0.23 {area_at(t=0.23, loss='central'):.1f} ha; low loss f* 1 {area_at(t=1.0, loss='low'):.1f} ha"
    )
    for c, y, g, a in data:
        print(
            f"{c} {y}: {g} growers, {a:,.1f} ha, {a / g:.1f} ha per grower, {'at or over' if a / g >= a1 else 'under'}"
        )
    for c in COUNTRIES:
        sel = [(g, a) for cc, _, g, a in data if cc == c]
        if sel:
            print(
                f"{c} pooled: {sum(a for _, a in sel) / sum(g for g, _ in sel):.1f} ha per grower over {len(sel)} years"
            )
    if len(data) < MIN_ROWS:
        print(f"verdict: void ({len(data)} country-years, fewer than {MIN_ROWS})")
        return
    under = sum(a / g < a1 for _, _, g, a in data) / len(data)
    if under >= 0.5:
        verdict = "contradicts"
    elif 1 - under >= CONSISTENT_SHARE:
        verdict = "consistent"
    else:
        verdict = "mixed"
    print(f"verdict: {verdict} ({1 - under:.0%} of {len(data)} country-years at or over {a1:.1f} ha per grower)")


if __name__ == "__main__":
    main()
