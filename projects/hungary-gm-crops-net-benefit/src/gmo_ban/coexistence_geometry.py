"""Rerun the coexistence cost with the refuge on the GM-sown area and the strip as the only ungrowable land (probe.md,
amendment 2026-12-05b), alone and with the seed-premium and Great Plain reruns.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.coexistence_geometry
"""

import math
from pathlib import Path

import yaml

inp = yaml.safe_load(Path("data/inputs.yaml").read_text(encoding="utf-8"))
P = sum(inp["price_eur_t"]["values"].values()) / len(inp["price_eur_t"]["values"])
Y_NAT = sum(inp["yield_t_ha"]["values"].values()) / len(inp["yield_t_ha"]["values"])
Y_REG = 5.74  # Great Plain 2020-2025 mean, referee_reruns.txt
CAP = inp["loss_kg_ha"]["cap_share"]
G = inp["gmo_free_premium_eur_t"]
S0 = inp["seed_premium_eur_ha"]["central"]
S_HIGH = 48.17  # Gomez-Barbero et al. 2008, top of Table 1's range
SHARES = {"low": 0.05, "central": 0.125, "high": 0.20}
REFUGE = {"low": 0.10, "central": 0.15, "high": 0.20}  # Act XXVII of 1998 s. 21/B(10): 10-20% of GM-sown area
FIELD_HA = {"low": 100, "central": 50, "high": 20}
BUFFER_M = 400  # Decree 86/2006 FVM Annex 2


def c_share(*, level: str) -> float:
    """Return the coexistence cost as a share of the gain; a strip covering the whole field is not growable."""
    side = math.sqrt(FIELD_HA[level] * 10_000)
    if side <= BUFFER_M:
        raise ValueError(f"{FIELD_HA[level]} ha field lies wholly inside the {BUFFER_M} m strip: not growable")
    return 1 - (1 - BUFFER_M / side) * (1 - REFUGE[level])


def nb(*, y: float, loss: str, s: float, c: float, g: float) -> tuple[float, float]:
    """Return per-hectare NB and break-even premium G*."""
    gain = min(SHARES[loss] * y, CAP * y) * P
    return gain * (1 - c) - s - y * g, (gain * (1 - c) - s) / y


def verdict(*, pess: float, opt: float) -> str:
    """Apply the frozen verdict rule."""
    return "net benefit" if pess > 0 else "no net benefit" if opt < 0 else "inconclusive"


c = {k: c_share(level=k) for k in FIELD_HA}
for k, v in c.items():
    side = math.sqrt(FIELD_HA[k] * 10_000)
    strip = BUFFER_M / side
    print(f"{k}: {FIELD_HA[k]} ha, side {side:.0f} m, strip {strip:.3f}, refuge {REFUGE[k]:.2f}, C {v:.3f}")

print("\nCoexistence alone (national Y, S 14.89)")
pess, _ = nb(y=Y_NAT, loss="low", s=S0, c=c["high"], g=G["high"])
opt, _ = nb(y=Y_NAT, loss="high", s=S0, c=c["low"], g=G["low"])
cen, gstar = nb(y=Y_NAT, loss="central", s=S0, c=c["central"], g=G["central"])
print(f"NB pess (20 ha) {pess:.1f}, opt (100 ha) {opt:.1f}, central (50 ha) {cen:.1f}; G* central {gstar:.1f}")
print(f"verdict {verdict(pess=pess, opt=opt)}")
for loss in ("low", "central", "high"):
    v, gs = nb(y=Y_NAT, loss=loss, s=S0, c=c["low"], g=0)
    print(f"  100 ha, {loss} loss, G 0: NB {v:.1f}, G* {gs:.1f}")

print("\nAll three (Great Plain Y, S 14.89/48.17)")
pess, _ = nb(y=Y_REG, loss="low", s=S_HIGH, c=c["high"], g=G["high"])
opt, _ = nb(y=Y_REG, loss="high", s=S0, c=c["low"], g=G["low"])
print(f"NB pess {pess:.1f}, opt {opt:.1f}; verdict {verdict(pess=pess, opt=opt)}")
