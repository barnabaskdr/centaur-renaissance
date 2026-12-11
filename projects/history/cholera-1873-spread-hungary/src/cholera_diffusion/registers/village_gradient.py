"""Test the Szabolcs register onsets under `docs/register_onset_rule.md`: T1 against the physician's months, T2 Model A.
Villages take the 1872 rail and Duna/Tisza flags of the 99-town table from `build_diffusion`, and its OLS helper.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.registers.village_gradient
"""

import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import yaml

from cholera_diffusion.diffusion.build_diffusion import (
    ON_RAIL_KM,
    ON_RIVER_KM,
    OPEN_BY,
    RAIL_KINDS,
    RIVERS,
    along,
    hav,
    nearest,
    rail_graph,
    stem,
    year,
)
from cholera_diffusion.diffusion.fit_covariates import NAMES, ols, report

# The physician's month for each village he names (Szabolcs 1873 no. 5), under the register file's place names.
MONTHS = {
    "Szalóka": (1872, 11),
    "Tuzsér": (1872, 11),
    **dict.fromkeys(
        [
            "Mogyorós",
            "Mándok",
            "Zsurk",
            "Eszeny",
            "Eperjeske",
            "Tiszaszentmárton",
            "Gyulaháza",
            "Halász",
            "Balsa",
            "Vis",
            "Kenézlő",
            "Zalkod",
            "Rakamaz",
            "Nagyfalu",
            "Báj",
            "Gáva",
            "Ó-Vencsellő",
            "Bercel",
            "Tiszaladány",
            "Csobaj",
        ],
        (1872, 12),
    ),
    "Szentmihály": (1873, 1),
    "Buj": (1873, 1),
}
T1_PASS = 0.8
T1_SLACK = timedelta(days=7)
T2_MIN = 15


def in_month(onset: date, *, month: tuple[int, int]) -> bool:
    """Say whether the onset falls in the month or within T1_SLACK of it."""
    first = date(*month, 1)
    after = date(month[0] + month[1] // 12, month[1] % 12 + 1, 1)
    return first - T1_SLACK <= onset < after + T1_SLACK


def main() -> int:
    """Run T1 and T2 on the named register onsets and write the village table."""
    root = Path.cwd()
    rows = [r for r in yaml.safe_load((root / "data/szabolcs_registers.yaml").read_text()) if r["kind"] == "named"]
    t1 = [(r["place"], r["onset"], MONTHS[r["place"]]) for r in rows if r["place"] in MONTHS]
    hits = [p for p, onset, month in t1 if in_month(onset, month=month)]
    share = len(hits) / len(t1)
    print(f"T1: {len(hits)} of {len(t1)} dated villages in their month or within 7 days ({share:.1%})")
    for place, onset, month in t1:
        if place not in hits:
            print(f"    miss {place:<18} onset {onset}, physician {month[0]}-{month[1]:02d}")
    t1_pass = share >= T1_PASS
    print(f"T1 {'PASS' if t1_pass else 'FAIL'} at the {T1_PASS:.0%} line")

    rail = [
        w
        for w in json.loads((root / "dl/data/ohm_rail.json").read_text())["elements"]
        if w["tags"].get("railway") in RAIL_KINDS
        and (y := year(w["tags"], "start_date"))
        and y <= OPEN_BY
        and (not (e := year(w["tags"], "end_date")) or e > OPEN_BY)
    ]
    nodes = list(rail_graph(rail))
    rivers = json.loads((root / "dl/data/osm_rivers.json").read_text())["elements"]
    stems = {name: stem(rivers, names=names) for name, names in RIVERS.items()}
    with (root / "out/places_1873.tsv").open(newline="") as f:
        munkacs = next(r for r in csv.DictReader(f, delimiter="\t") if r["place"] == "Munkács")
    seed = (float(munkacs["lat"]), float(munkacs["lon"]))

    table = []
    for r in rows:
        point = (float(r["at"][0]), float(r["at"][1]))
        _, rail_km = nearest(nodes, point=point)
        river_km = min(along(chain, point=point)[0] for chain in stems.values())
        table.append(
            {
                "place": r["place"],
                "wikidata": r["wikidata"],
                "onset": r["onset"].isoformat(),
                "day": (r["onset"] - date(1872, 12, 1)).days,
                "wave1": r["wave1"],
                "gc_km_seed": round(hav(point, b=seed), 1),
                "rail_km": round(rail_km, 1),
                "on_rail_1872": int(rail_km <= ON_RAIL_KM),
                "river_km": round(river_km, 1),
                "river": int(river_km <= ON_RIVER_KM),
            }
        )
    out = root / "out/szabolcs_villages.tsv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(table)
    print(f"wrote {out.relative_to(root)}: {len(table)} villages")

    y = np.array([t["day"] for t in table], dtype=float)
    km = np.array([t["gc_km_seed"] for t in table])
    x = np.column_stack([km, [t["on_rail_1872"] for t in table], [t["river"] for t in table]]).astype(float)
    print(f"km from Munkács {km.min():.0f}-{km.max():.0f}; on rail {int(x[:, 1].sum())}; river {int(x[:, 2].sum())}")
    verdict = "VOID (T1 failed)" if not t1_pass else "INCONCLUSIVE (n < 15)" if len(y) < T2_MIN else "frozen"
    print(f"T2 status: {verdict}; the fits below are {'the claim' if verdict == 'frozen' else 'exploratory'}")
    report("model A  day ~ km + rail + river", rows=ols(y, x=x, labels=list(NAMES)), n=len(y))
    report("simple   day ~ km", rows=ols(y, x=km[:, None], labels=["gc_km_seed"]), n=len(y))
    wave1 = np.array([t["wave1"] != 0 for t in table])
    report(
        "simple   day ~ km, villages with a named wave-1 burial",
        rows=ols(y[wave1], x=km[wave1][:, None], labels=["gc_km_seed"]),
        n=int(wave1.sum()),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
