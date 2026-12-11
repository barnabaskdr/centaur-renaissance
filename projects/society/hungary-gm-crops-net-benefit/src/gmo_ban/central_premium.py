"""Replace the Spanish seed premium S with Central European MON 810 seed premiums (probe.md, amendment 2026-12-10d)
and reprice the damaging-year corners and the average-year break-even share f*.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.central_premium QUOTES_CSV
(columns: source,country,year,amount,currency,per_eur,basis; basis is ha or unit, a 50,000-seed bag)
"""

import csv
import statistics
import sys

from gmo_ban.outbreak_years import FIELD_HA, S, gain, kept

SEEDS_PER_HA = 75_000  # mid of the 70,000-80,000 grain-maize sowing rates; a unit is 50,000 seeds
MIN_QUOTES = 2
CORNERS = (("low", "high"), ("central", "central"), ("high", "low"))  # (loss, field): 20, 50 and 100 ha


def eur_ha(*, amount: float, per_eur: float, basis: str) -> float:
    """Return one quote in EUR per hectare."""
    per = {"ha": 1.0, "unit": SEEDS_PER_HA / 50_000}[basis]
    return amount / per_eur * per


def main() -> None:
    """Print the quotes, the new S range, the damaging-year verdict and f* per corner."""
    with open(sys.argv[1], encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    quotes = []
    for r in rows:
        v = eur_ha(amount=float(r["amount"]), per_eur=float(r["per_eur"]), basis=r["basis"])
        quotes.append(v)
        print(
            f"{r['source']} ({r['country']} {r['year']}): {r['amount']} {r['currency']}/{r['basis']} = {v:.2f} EUR/ha"
        )
    if len(quotes) < MIN_QUOTES:
        raise SystemExit(f"void: {len(quotes)} quotes, fewer than {MIN_QUOTES}")
    s = {"low": min(quotes), "central": statistics.median(quotes), "high": max(quotes)}
    print(f"S low {s['low']:.2f}, central {s['central']:.2f}, high {s['high']:.2f} EUR/ha (Spanish central {S:.2f})")
    pess = gain(loss="low") * kept(level="high") - s["high"]
    opt = gain(loss="high") * kept(level="low") - s["low"]
    verdict = "net benefit" if pess > 0 else "no net benefit" if opt < 0 else "inconclusive"
    print(f"damaging year, G 0: pess (20 ha, low loss, S high) {pess:.1f}; opt (100 ha, high loss, S low) {opt:.1f}")
    print(f"verdict {verdict}")
    for loss, field in CORNERS:
        per_year = gain(loss=loss) * kept(level=field)
        fs = " / ".join(f"{s[k] / per_year:.3f}" for k in ("low", "central", "high"))
        print(f"{loss} loss, {FIELD_HA[field]} ha: break-even f at S low/central/high {fs}")


if __name__ == "__main__":
    main()
