"""Apply the frozen MON 810 net-benefit rule in probe.md to data/inputs.yaml and print the verdict.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.net_benefit
"""

from pathlib import Path

import yaml

inp = yaml.safe_load(Path("data/inputs.yaml").read_text(encoding="utf-8"))
y = sum(inp["yield_t_ha"]["values"].values()) / len(inp["yield_t_ha"]["values"])
p = sum(inp["price_eur_t"]["values"].values()) / len(inp["price_eur_t"]["values"])
area = sum(inp["area_kha"]["values"].values()) / len(inp["area_kha"]["values"]) * 1000
cap = inp["loss_kg_ha"]["cap_share"] * y * 1000


def nb(level_a: str, *, level_cost: str, g: float | None = None) -> tuple[float, float]:
    """Per-hectare NB and break-even premium G* for one corner of the input box."""
    gain = min(inp["loss_kg_ha"][level_a], cap) / 1000 * p
    s, c = inp["seed_premium_eur_ha"][level_cost], inp["coexistence_eur_ha"][level_cost]
    g = inp["gmo_free_premium_eur_t"][level_cost] if g is None else g
    return gain - s - y * g - c, (gain - s - c) / y


print(f"Y {y:.2f} t/ha, P {p:.1f} EUR/t, revenue {y * p:.0f} EUR/ha, loss cap {cap:.0f} kg/ha")
pess, _ = nb("low", level_cost="high")
opt, _ = nb("high", level_cost="low")
cen, gstar = nb("central", level_cost="central")
print(f"NB pessimistic {pess:.1f}, optimistic {opt:.1f}, central {cen:.1f} EUR/ha")
print(
    f"G* low {nb('low', level_cost='central')[1]:.1f}, central {gstar:.1f}, "
    f"high {nb('high', level_cost='central')[1]:.1f} EUR/t"
)
hp = inp["high_pressure_share"] * area
print(f"High-pressure area {hp / 1000:.0f} kha; central NB there {cen * hp / 1e6:.1f} M EUR/yr")
verdict = "net benefit" if pess > 0 else "no net benefit" if opt < 0 else "inconclusive"
print("Verdict:", verdict)
