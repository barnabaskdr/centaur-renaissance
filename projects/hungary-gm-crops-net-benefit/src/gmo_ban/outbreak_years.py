"""Price MON 810 over an average year (probe.md, amendment 2026-12-10): break-even share of damaging corn-borer years
per field size, and, given a light-trap year series, its damaging-year share f and the frozen verdict.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.outbreak_years [SERIES_CSV]  (columns: year,catch_per_trap)
"""

import csv
import math
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

inp = yaml.safe_load(Path("data/inputs.yaml").read_text(encoding="utf-8"))
P = sum(inp["price_eur_t"]["values"].values()) / len(inp["price_eur_t"]["values"])
Y = sum(inp["yield_t_ha"]["values"].values()) / len(inp["yield_t_ha"]["values"])
CAP = inp["loss_kg_ha"]["cap_share"]
S = inp["seed_premium_eur_ha"]["central"]
SHARES = {"low": 0.05, "central": 0.125, "high": 0.20}  # Szeőke 2019, loss in a damaging year
REFUGE = {"low": 0.10, "central": 0.15, "high": 0.20}  # as coexistence_geometry.py
FIELD_HA = {"low": 100, "central": 50, "high": 20}
BUFFER_M = 400
MULTIPLES = (2.0, 1.5, 3.0)  # damaging-year line as a multiple of the series median; the first decides
MIN_YEARS = 15


def kept(*, level: str) -> float:
    """Return the share of the gain left after the 400 m strip and the refuge."""
    side = math.sqrt(FIELD_HA[level] * 10_000)
    return (1 - BUFFER_M / side) * (1 - REFUGE[level])


def gain(*, loss: str) -> float:
    """Return the per-hectare gain in a damaging year, capped."""
    return min(SHARES[loss], CAP) * Y * P


def expected_nb(*, f: float, loss: str, field: str) -> float:
    """Return the average-year NB with G = 0 and no gain in a non-damaging year."""
    return f * gain(loss=loss) * kept(level=field) - S


def _binom_cdf(*, k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def _solve(fn: Callable[[float], float], *, target: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fn(mid) > target else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(*, k: int, n: int) -> tuple[float, float]:
    """Return the exact two-sided 95% interval for k damaging years out of n."""
    low = 0.0 if k == 0 else _solve(lambda p: _binom_cdf(k=k - 1, n=n, p=p), target=0.975)
    high = 1.0 if k == n else _solve(lambda p: _binom_cdf(k=k, n=n, p=p), target=0.025)
    return low, high


def main() -> None:
    """Print the break-even f per corner, then the series verdict when a series is given."""
    print(f"Y {Y:.2f} t/ha, P {P:.1f} EUR/t, S {S:.2f} EUR/ha, G 0")
    for loss, field in (("low", "high"), ("central", "central"), ("high", "low")):
        g, k = gain(loss=loss), kept(level=field)
        print(
            f"{loss} loss, {FIELD_HA[field]} ha: damaging-year gain {g:.1f}, kept {k:.3f}, break-even f {S / (g * k):.3f}"
        )
    if len(sys.argv) < 2:
        print("no series given: f not read")
        return
    with open(sys.argv[1], encoding="utf-8") as fh:
        rows = {int(r["year"]): float(r["catch_per_trap"]) for r in csv.DictReader(fh)}
    if len(rows) < MIN_YEARS:
        raise SystemExit(f"void: {len(rows)} years, fewer than {MIN_YEARS}")
    med = statistics.median(rows.values())
    print(f"series {min(rows)}-{max(rows)}, {len(rows)} years, median catch {med:.1f}")
    for m in MULTIPLES:
        k = sum(v >= m * med for v in rows.values())
        lo, hi = clopper_pearson(k=k, n=len(rows))
        pess = expected_nb(f=lo, loss="low", field="high")
        opt = expected_nb(f=hi, loss="high", field="low")
        verdict = "net benefit" if pess > 0 else "no net benefit" if opt < 0 else "inconclusive"
        tag = "decides" if m == MULTIPLES[0] else "sensitivity"
        print(f"x{m} median ({tag}): f {k}/{len(rows)} = {k / len(rows):.3f} [{lo:.3f}, {hi:.3f}]")
        print(
            f"  pess (20 ha, low loss, f low) {pess:.1f}; opt (100 ha, high loss, f high) {opt:.1f}; verdict {verdict}"
        )
        for field in ("low", "central", "high"):
            v = [expected_nb(f=f, loss="central", field=field) for f in (lo, k / len(rows), hi)]
            print(f"  {FIELD_HA[field]} ha, central loss: NB {v[0]:.1f} / {v[1]:.1f} / {v[2]:.1f}")


if __name__ == "__main__":
    main()
