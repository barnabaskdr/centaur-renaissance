"""EU-scope MON 810 arithmetic outside the frozen test: per excluded state, the corn-borer loss at which NB = 0.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.eu.eu_break_even
"""

import itertools
import json
from pathlib import Path

FETCHED = Path(__file__).resolve().parents[3] / "dl/fetched"
YEARS = [str(y) for y in range(2020, 2025)]
S, G, C = 14.89, 1.3, 0.0


def _rows(name: str) -> dict[tuple[str, str, str], float]:
    d = json.loads((FETCHED / name).read_text())
    cats = [sorted(d["dimension"][k]["category"]["index"].items(), key=lambda x: x[1]) for k in d["id"]]
    out = {}
    for n, combo in enumerate(itertools.product(*cats)):
        if str(n) in d["value"]:
            key = dict(zip(d["id"], [c[0] for c in combo], strict=True))
            out[key["geo"], key.get("strucpro", "P"), key["time"]] = d["value"][str(n)]
    return out


def _mean(rows: dict, *, geo: str, what: str) -> float | None:
    vals = [rows[geo, what, y] for y in YEARS if (geo, what, y) in rows]
    return sum(vals) / len(vals) if vals else None


ay, pr = _rows("eurostat_eu_maize_area_yield.json"), _rows("eurostat_eu_maize_price.json")
hu_price = _mean(pr, geo="HU", what="P")
if hu_price is None:
    raise SystemExit("no Hungarian maize price to fall back on")
# Whole-territory exclusions in Implementing Decision 2016/321's Annex (Germany "except for research purposes").
EXCLUDED = ["BG", "DK", "DE", "EL", "FR", "HR", "IT", "CY", "LV", "LT", "LU", "HU", "MT", "NL", "AT", "PL", "SI"]
for geo in EXCLUDED:
    area, y = _mean(ay, geo=geo, what="AR_THS_HA"), _mean(ay, geo=geo, what="YLD_HUMD_EU_T_HA")
    if area is None or y is None or area < 100:
        continue
    p100 = _mean(pr, geo=geo, what="P")
    p = (p100 if p100 is not None else hu_price) * 10
    breakeven = (S + y * G + C) / (y * p)
    print(
        f"{geo}: {area:.0f} kha, Y {y:.2f} t/ha, P {p:.0f} EUR/t{'' if p100 else ' (HU price)'}; "
        f"break-even loss {breakeven:.1%}"
    )
