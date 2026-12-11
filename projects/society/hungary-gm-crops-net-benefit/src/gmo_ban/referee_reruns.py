"""Rerun the frozen MON 810 rule for the three referee callouts (probe.md, amendment 2026-12-05): seed premium,
Great Plain yields, and refuge plus isolation costs, apart and together.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.referee_reruns
"""

import itertools
import json
import math
import re
from pathlib import Path

import yaml

inp = yaml.safe_load(Path("data/inputs.yaml").read_text(encoding="utf-8"))
P = sum(inp["price_eur_t"]["values"].values()) / len(inp["price_eur_t"]["values"])
Y_NAT = sum(inp["yield_t_ha"]["values"].values()) / len(inp["yield_t_ha"]["values"])
SHARES = {"low": 0.05, "central": 0.125, "high": 0.20}
S = {"low": 14.89, "central": (14.89 + 48.17) / 2, "high": 48.17}
REFUGE = 0.20  # Act XXVII of 1998 s. 21/B(10): refuge of 10-20% of the GM-sown area
BUFFER_M = 400  # Decree 86/2006 FVM Annex 2: minimum buffer for maize
FIELD_HA = {"low": 100, "central": 50, "high": 20}
REGIONS = {"HU32": "Észak-Alföld", "HU33": "Dél-Alföld"}


# Eurostat JSON-stat: flat value index over the product of dimension categories, each sorted by its index.
def _eurostat() -> dict[tuple[str, str, str], float]:
    d = json.loads(Path("dl/fetched/apro_cpshr_hu_maize.json").read_text(encoding="utf-8"))
    cats = [sorted(d["dimension"][k]["category"]["index"].items(), key=lambda kv: kv[1]) for k in d["id"]]
    out = {}
    for i, combo in enumerate(itertools.product(*cats)):
        if str(i) in d["value"]:
            key = dict(zip(d["id"], (c for c, _ in combo), strict=True))
            out[(key["geo"], key["strucpro"], key["time"])] = d["value"][str(i)]
    return out


# KSH STADAT 19.1.2.5: a region's rows appear per section (area ha, production t, yield); last column is 2025.
def _ksh_2025(*, region: str) -> tuple[float, float]:
    t = Path("dl/fetched/ksh_mez0072.html").read_text(encoding="utf-8")
    rows = re.findall(rf"<th[^>]*>{region}</th>\s*<th[^>]*>régió</th>(.*?)</tr>", t, flags=re.S)
    last = [float(re.findall(r">([\d ]+)</td>", r)[-1].replace(" ", "")) for r in rows[:2]]
    return last[0], last[1]


def regional_yield() -> float:
    """Return the 2020-2025 mean of the Great Plain's yearly area-weighted grain-maize yield, t/ha."""
    e = _eurostat()
    yields = {}
    for year in range(2020, 2026):
        area = prod = 0.0
        for geo, name in REGIONS.items():
            if (geo, "AR_THS_HA", str(year)) in e:
                area += e[(geo, "AR_THS_HA", str(year))] * 1000
                prod += e[(geo, "HPRD_HUMD_EU_THS_T", str(year))] * 1000
            else:
                a, q = _ksh_2025(region=name)
                area, prod = area + a, prod + q
        yields[year] = prod / area
    print("Great Plain yield by year:", {k: round(v, 2) for k, v in yields.items()})
    return sum(yields.values()) / len(yields)


def nb(*, y: float, loss: str, s: float, c_share: float, g: float) -> tuple[float, float]:
    """Per-hectare NB and break-even premium G* with coexistence cost as a share of the corner's gain."""
    gain = min(SHARES[loss] * y, inp["loss_kg_ha"]["cap_share"] * y) * P
    return gain * (1 - c_share) - s - y * g, (gain * (1 - c_share) - s) / y


def isolation_share(level: str) -> float | None:
    """Return the field share in a conventional strip of width BUFFER_M along one side, or None if infeasible."""
    side = math.sqrt(FIELD_HA[level] * 10_000)
    return None if side / 2 < BUFFER_M else BUFFER_M / side


def verdict(*, pess: float, opt: float) -> str:
    """Apply the frozen verdict rule."""
    return "net benefit" if pess > 0 else "no net benefit" if opt < 0 else "inconclusive"


G = inp["gmo_free_premium_eur_t"]
y_reg = regional_yield()
print(f"Y national {Y_NAT:.2f}, Great Plain {y_reg:.2f} t/ha; P {P:.1f} EUR/t; cap share 0.0958")

print("\n1. Seed premium")
pess, _ = nb(y=Y_NAT, loss="low", s=S["high"], c_share=0, g=G["high"])
opt, _ = nb(y=Y_NAT, loss="high", s=S["low"], c_share=0, g=G["low"])
cen, gstar = nb(y=Y_NAT, loss="central", s=S["central"], c_share=0, g=G["central"])
print(f"S {S['low']:.2f}/{S['central']:.2f}/{S['high']:.2f}; NB pess {pess:.1f}, opt {opt:.1f}, central {cen:.1f}")
print(f"G* central {gstar:.1f} EUR/t; verdict {verdict(pess=pess, opt=opt)}")

print("\n2. Great Plain yields")
s0 = inp["seed_premium_eur_ha"]["central"]
pess, _ = nb(y=y_reg, loss="low", s=s0, c_share=0, g=G["high"])
opt, _ = nb(y=y_reg, loss="high", s=s0, c_share=0, g=G["low"])
cen, gstar = nb(y=y_reg, loss="central", s=s0, c_share=0, g=G["central"])
print(f"loss low/high {SHARES['low'] * y_reg * 1000:.0f}/{SHARES['high'] * y_reg * 1000:.0f} kg/ha")
print(f"cap {inp['loss_kg_ha']['cap_share'] * y_reg * 1000:.0f} kg/ha")
print(f"NB pess {pess:.1f}, opt {opt:.1f}, central {cen:.1f}; G* central {gstar:.1f}")
print(f"verdict {verdict(pess=pess, opt=opt)}")

print("\n3. Refuge and isolation")
iso = {k: isolation_share(k) for k in FIELD_HA}
for k, v in iso.items():
    side = math.sqrt(FIELD_HA[k] * 10_000)
    state = "infeasible" if v is None else f"strip share {v:.3f}"
    print(f"{k}: {FIELD_HA[k]} ha field, side {side:.0f} m, buffer {BUFFER_M} m: {state}")
if iso["high"] is None:
    print("Pessimistic corner: MON 810 cannot be grown on a 20 ha field beside a conventional neighbour")
if iso["low"] is not None:
    c_low = REFUGE + iso["low"]
    opt, _ = nb(y=Y_NAT, loss="high", s=s0, c_share=c_low, g=G["low"])
    print(f"Optimistic corner (100 ha, C {c_low:.2f} of gain): NB {opt:.1f}; sign {'+' if opt > 0 else '-'}")
    for loss in ("low", "central", "high"):
        v, gs = nb(y=Y_NAT, loss=loss, s=s0, c_share=c_low, g=0)
        print(f"  100 ha, {loss} loss, G 0: NB {v:.1f}, G* {gs:.1f}")
    pess_refuge, _ = nb(y=Y_NAT, loss="low", s=s0, c_share=REFUGE, g=G["high"])
    print(f"Refuge alone, pessimistic: NB {pess_refuge:.1f}")
    print(f"verdict {'no net benefit' if opt < 0 else 'infeasible on the pessimistic field; see optimistic'}")

print("\n4. All three together")
if iso["low"] is not None:
    opt, _ = nb(y=y_reg, loss="high", s=S["low"], c_share=REFUGE + iso["low"], g=G["low"])
    print(f"Optimistic (low S, Great Plain high loss, 100 ha C, G 0): NB {opt:.1f}")
    print(f"verdict {'no net benefit' if opt < 0 else 'not settled: pessimistic corner infeasible'}")
