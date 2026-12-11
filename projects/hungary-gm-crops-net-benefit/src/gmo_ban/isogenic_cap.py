"""Replace FMC's spray-trial cap with Hungarian MON 810-versus-isogenic yield gaps (probe.md, amendment 2026-12-10b)
and reprice the damaging-year and average-year NB under it.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.isogenic_cap GAPS_CSV  (columns: source,site,year,gap_pct)
"""

import csv
import statistics
import sys

from gmo_ban.outbreak_years import FIELD_HA, SHARES, P, S, Y, kept

MIN_SEASONS = 3


def nb(*, cap: float, loss: str, field: str, f: float) -> float:
    """Return the NB per hectare with the gain capped at cap, G = 0 and damaging-year share f."""
    return f * min(SHARES[loss], cap) * Y * P * kept(level=field) - S


def main() -> None:
    """Print the trial-season gaps, the new caps and the frozen verdict."""
    with open(sys.argv[1], encoding="utf-8") as fh:
        rows = [(r["source"], r["site"], int(r["year"]), float(r["gap_pct"]) / 100) for r in csv.DictReader(fh)]
    seasons = {(site, year): [] for _, site, year, _ in rows}
    for _, site, year, gap in rows:
        seasons[site, year].append(gap)
    gaps = [statistics.mean(v) for v in seasons.values()]
    if len(gaps) < MIN_SEASONS:
        raise SystemExit(f"void: {len(gaps)} trial-seasons, fewer than {MIN_SEASONS}")
    mean_cap, max_cap = max(statistics.mean(gaps), 0.0), max(max(gaps), 0.0)
    print(
        f"{len(gaps)} trial-seasons from {len({r[0] for r in rows})} sources; gap mean {mean_cap:.3f}, max {max_cap:.3f}"
    )
    pess = nb(cap=mean_cap, loss="low", field="high", f=1.0)
    opt = nb(cap=max_cap, loss="high", field="low", f=1.0)
    verdict = "net benefit" if pess > 0 else "no net benefit" if opt < 0 else "inconclusive"
    print(f"damaging year: pess (20 ha, low loss, mean cap) {pess:.1f}; opt (100 ha, high loss, max cap) {opt:.1f}")
    print(f"verdict {verdict}")
    for name, cap in (("mean", mean_cap), ("max", max_cap)):
        for field in ("low", "central", "high"):
            per_year = min(SHARES["central"], cap) * Y * P * kept(level=field)
            be = S / per_year if per_year > 0 else float("inf")
            print(
                f"  {name} cap, {FIELD_HA[field]} ha, central loss: damaging-year NB "
                f"{nb(cap=cap, loss='central', field=field, f=1.0):.1f}, break-even f {be:.3f}"
            )


if __name__ == "__main__":
    main()
