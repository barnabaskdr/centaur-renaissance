"""R5 rail half of `docs/referee_refit_rule.md`, per town as its 2026-12-11 amendment sets: each town within 8 km of an
OHM line open by 1872, its earliest OHM opening year there against the published opening of its first line
(`data/rail_openings.yaml`, from Strach 1898); checked if 90% agree within one year. Log: `out/rail_check.log`.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.diffusion.rail_check
"""

import csv
import json
from pathlib import Path

import yaml

from cholera_diffusion.diffusion.build_diffusion import ON_RAIL_KM, OPEN_BY, RAIL_KINDS, hav, year

TOLERANCE_YEARS = 1
PASS_SHARE = 0.90


def main() -> int:
    """Compare each on-rail town's earliest OHM opening year with the published table."""
    root = Path(__file__).resolve().parents[3]
    towns = [
        t for t in csv.DictReader((root / "out/diffusion_1873.tsv").open(), delimiter="\t") if t["on_rail_1872"] == "1"
    ]
    ways = [
        (y, w)
        for w in json.loads((root / "dl/data/ohm_rail.json").read_text())["elements"]
        if w["tags"].get("railway") in RAIL_KINDS
        and (y := year(w["tags"], "start_date"))
        and y <= OPEN_BY
        and (not (e := year(w["tags"], "end_date")) or e > OPEN_BY)
    ]
    table = yaml.safe_load((root / "data/rail_openings.yaml").read_text())["towns"]
    agree = 0
    missing = 0
    for t in towns:
        here = (float(t["lat"]), float(t["lon"]))
        ohm = min(
            y for y, w in ways if any(hav(here, b=(g["lat"], g["lon"])) <= ON_RAIL_KM for g in w.get("geometry", []))
        )
        row = table.get(t["place"])
        if row is None:
            missing += 1
            print(f"❌ {t['place']}: OHM {ohm}, no published date")
            continue
        ok = abs(ohm - row["opened"]) <= TOLERANCE_YEARS
        agree += ok
        print(f"{'✅' if ok else '✗'} {t['place']}: OHM {ohm}, published {row['opened']} ({row['section']})")
    share = agree / len(towns)
    verdict = "checked" if share >= PASS_SHARE else "not checked"
    print(f"towns within {ON_RAIL_KM:.0f} km of an OHM line: {len(towns)}; no published date: {missing}")
    print(f"within {TOLERANCE_YEARS} year: {agree}; share {share:.1%} against {PASS_SHARE:.0%}: layer {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
