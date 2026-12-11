"""Add a fumonisin term to the average-year break-even f* (probe.md, frozen 2026-12-11): Hungarian survey lots over the
EU limit that a 30.6% Bt cut would bring under it, times the value an over-limit lot loses, every year on the kept area.
Inputs: out/fumonisin.csv (source,years,samples,share_over,median_ug_kg,discount_eur_t; the last two may be blank).
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.bounds.fumonisin_term"""

import csv
import math
import re
import statistics
from pathlib import Path
from statistics import NormalDist

from gmo_ban.outbreak_years import FIELD_HA, P, S, Y, gain, kept

CSV = Path("out/fumonisin.csv")
LIMIT = 4000.0  # µg/kg FB1+FB2, unprocessed maize, Regulation (EU) 2023/915
CUT = 0.306  # Pellegrino et al. 2018, fumonisin reduction in GE maize
MIN_SAMPLES = 30
MARGIN = 0.05
NUM = re.compile(r"\d{1,6}(\.\d+)?")


def _num(*, text: str, blank_ok: bool) -> float | None:
    if blank_ok and text == "":
        return None
    if not NUM.fullmatch(text):
        raise SystemExit(f"bad number: {text!r}")
    return float(text)


def rows() -> list[tuple[str, int, float, float | None, float | None]]:
    """Return validated (source, samples, share over, median, discount) rows."""
    out = []
    with CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(_num(text=r["samples"], blank_ok=False) or 0)
            q = _num(text=r["share_over"], blank_ok=False) or 0.0
            if not 0 <= q <= 1:
                raise SystemExit(f"share out of range: {q}")
            med = _num(text=r["median_ug_kg"], blank_ok=True)
            disc = _num(text=r["discount_eur_t"], blank_ok=True)
            out.append((r["source"][:80], n, q, med, disc))
    return out


def rescued(*, q: float, med: float | None) -> float:
    """Return the share of lots between the limit and limit/(1-CUT), from a lognormal through the median and q."""
    if med is None or not 0 < q < 0.5 or med >= LIMIT:
        return q
    sigma = math.log(LIMIT / med) / NormalDist().inv_cdf(1 - q)
    return q - (1 - NormalDist().cdf(math.log(LIMIT / (1 - CUT) / med) / sigma))


def f_star(*, loss: str, field: str, benefit: float) -> float:
    """Return break-even f with a yearly per-hectare benefit on the kept area, floored at 0."""
    k = kept(level=field)
    return max(0.0, (S / k - benefit) / gain(loss=loss))


def main() -> None:
    """Print the pooled exceedance, the term and the frozen verdict."""
    data = rows()
    n = sum(r[1] for r in data)
    if n < MIN_SAMPLES:
        raise SystemExit(f"void: {n} samples, fewer than {MIN_SAMPLES}")
    q = sum(r[1] * r[2] for r in data) / n
    lognormal = all(r[3] is not None for r in data)
    resc = sum(r[1] * rescued(q=r[2], med=r[3]) for r in data) / n if lognormal else q
    discounts = [r[4] for r in data if r[4] is not None]
    c = statistics.median(discounts) if discounts else P
    print(f"{len(data)} survey(s), {n} samples, share over {LIMIT:.0f} µg/kg {q:.4f}")
    print(f"rescued share {resc:.4f} ({'lognormal' if lognormal else 'bound: every lot over'})")
    print(f"value lost per t {c:.1f} EUR ({'cited discount' if discounts else 'bound: whole price P'})")
    for name, b in (("frozen", resc * c * Y), ("bound", q * P * Y)):
        print(f"{name}: benefit {b:.2f} EUR/ha/yr")
        for loss, field in (("low", "high"), ("central", "central"), ("high", "low")):
            base, new = f_star(loss=loss, field=field, benefit=0), f_star(loss=loss, field=field, benefit=b)
            print(f"  {loss} loss, {FIELD_HA[field]} ha: f* {base:.3f} -> {new:.3f}")
    drop = f_star(loss="central", field="central", benefit=0) - f_star(
        loss="central", field="central", benefit=resc * c * Y
    )
    print(f"verdict: {'moves' if drop >= MARGIN else 'does not move'} (central f* drop {drop:.3f}, margin {MARGIN})")


if __name__ == "__main__":
    main()
