"""Frozen export-price proxy for the GMO-free premium: HU maize unit value to AT+DE minus other EU buyers.
Usage: lab.py run hungary-gm-crops-net-benefit gmo_ban.export_price_premium
"""

import itertools
import json
from pathlib import Path

EU: set[str] = {
    "AT",
    "BE",
    "BG",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "ES",
    "FI",
    "FR",
    "GR",
    "HR",
    "IE",
    "IT",
    "LT",
    "LU",
    "LV",
    "MT",
    "NL",
    "PL",
    "PT",
    "RO",
    "SE",
    "SI",
    "SK",
}
GMO_FREE: set[str] = {"AT", "DE"}
YEARS = [str(y) for y in range(2020, 2026)]

SRC = Path(__file__).resolve().parents[2] / "dl/fetched/comext_hu_maize_exports.json"
d = json.loads(SRC.read_text())
cats = [sorted(d["dimension"][k]["category"]["index"].items(), key=lambda x: x[1]) for k in d["id"]]
rows: dict[tuple[str, str], dict[str, float]] = {}
for n, combo in enumerate(itertools.product(*cats)):
    if str(n) in d["value"]:
        key = dict(zip(d["id"], [c[0] for c in combo], strict=False))
        rows.setdefault((key["partner"], key["time"]), {})[key["indicators"]] = d["value"][str(n)]

gaps = []


def pool(partners: set[str], *, y: str) -> tuple[float, float]:
    """Return the summed value and quantity of exports to PARTNERS in year Y."""
    v = q = 0.0
    for p in partners:
        r = rows.get((p, y), {})
        v, q = v + r.get("VALUE_IN_EUROS", 0), q + r.get("QUANTITY_IN_100KG", 0) / 10
    return v, q


for y in YEARS:
    big = {p for p in EU - GMO_FREE if rows.get((p, y), {}).get("QUANTITY_IN_100KG", 0) / 10 >= 10_000}
    (v1, q1), (v2, q2) = pool(GMO_FREE, y=y), pool(big, y=y)
    gap = v1 / q1 - v2 / q2
    gaps.append(gap)
    others = " ".join(sorted(big))
    print(
        f"{y}: AT+DE {q1 / 1000:.0f} kt at {v1 / q1:.1f}; "
        f"others {q2 / 1000:.0f} kt at {v2 / q2:.1f} ({others}); gap {gap:+.1f}"
    )
mean = sum(gaps) / len(gaps)
lo, hi = max(min(gaps), 0), max(max(gaps), 0)
print(f"G low {lo:.1f}, central {max(mean, 0):.1f}, high {hi:.1f} EUR/t (raw mean {mean:+.1f})")
