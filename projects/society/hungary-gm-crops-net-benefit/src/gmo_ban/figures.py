"""Draw the paper's figure: MON 810's net benefit per hectare against the GM-free price premium, from data/inputs.yaml.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.figures
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from probe_common import figstyle

inp = yaml.safe_load(Path("data/inputs.yaml").read_text(encoding="utf-8"))
y = sum(inp["yield_t_ha"]["values"].values()) / len(inp["yield_t_ha"]["values"])
p = sum(inp["price_eur_t"]["values"].values()) / len(inp["price_eur_t"]["values"])
cap = inp["loss_kg_ha"]["cap_share"] * y * 1000
s, c = inp["seed_premium_eur_ha"]["central"], inp["coexistence_eur_ha"]["central"]

figstyle.apply()
fig, ax = plt.subplots(figsize=(3.5, 2.6))
g = np.linspace(0, 25, 101)
ax.axhline(0, color=figstyle.INK2, lw=0.6)
for level, colour, style, name in (
    ("low", figstyle.INK2, "--", "low loss"),
    ("high", figstyle.INK, "-", "loss at cap"),
):
    loss = min(inp["loss_kg_ha"][level], cap)
    nb = loss / 1000 * p - s - y * g - c
    ax.plot(g, nb, color=colour, ls=style)
    figstyle.label_at(ax, g[-1], nb[-1], f"{name}\n({loss:.0f} kg/ha)", colour)
ax.set_xlabel("GM-free price premium (EUR/t)")
ax.set_ylabel("Net benefit of MON 810 (EUR/ha)")
ax.set_xlim(0, 25)
Path("out/fig").mkdir(parents=True, exist_ok=True)
fig.savefig("out/fig/net_benefit.png")
print("wrote out/fig/net_benefit.png")
