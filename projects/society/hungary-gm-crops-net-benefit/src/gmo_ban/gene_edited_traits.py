"""Frozen gene-edited-trait test: gross gain per hectare of avoided average-year loss, Hungary, Eurostat 2020-2024.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.gene_edited_traits
"""

import itertools
import json
from pathlib import Path

FETCHED = Path(__file__).resolve().parents[2] / "dl/fetched"
YEARS = [str(y) for y in range(2020, 2025)]
# Komáromi 2016 PhD p. 9 (5-8% in average years); Horváth 1995 p. 33 (60-90% of wheat area).
WHEAT_LOSS = (0.05, 0.065, 0.08)
WHEAT_AREA_SHARE = (0.60, 0.90)


def _vals(name: str, *, crop: str, what: str) -> list[float]:
    d = json.loads((FETCHED / name).read_text())
    cats = [sorted(d["dimension"][k]["category"]["index"].items(), key=lambda x: x[1]) for k in d["id"]]
    out = []
    for n, combo in enumerate(itertools.product(*cats)):
        key = dict(zip(d["id"], [c[0] for c in combo], strict=True))
        if str(n) in d["value"] and crop in key.values() and what in key.values() and key["time"] in YEARS:
            out.append(d["value"][str(n)])
    return out


y = sum(v := _vals("eurostat_hu_wheat_rape.json", crop="C1110", what="YLD_HUMD_EU_T_HA")) / len(v)
p = sum(v := _vals("eurostat_hu_wheat_rape_price.json", crop="01110000", what="EUR")) / len(v) * 10
area = _vals("eurostat_hu_wheat_rape.json", crop="C1110", what="AR_THS_HA")[-1]
lo, mid, hi = (y * p * share for share in WHEAT_LOSS)
print(f"Wheat: Y {y:.2f} t/ha, P {p:.1f} EUR/t; gross gain {lo:.0f} / {mid:.0f} / {hi:.0f} EUR/ha (5 / 6.5 / 8% loss)")
a_lo, a_hi = (area * s for s in WHEAT_AREA_SHARE)
print(
    f"Wheat: 2024 area {area:.0f} kha, affected {a_lo:.0f}-{a_hi:.0f} kha; "
    f"national {lo * a_lo / 1000:.0f}-{hi * a_hi / 1000:.0f} M EUR/yr gross"
)
print("Rapeseed (Sclerotinia): unpriced, no Hungarian average-year loss share found")
print("Maize (drought, VIB/ILVO): unpriced, no field-measured trait effect")
