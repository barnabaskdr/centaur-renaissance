"""Test the town gradient out of sample on the gazette's county onsets, under `docs/county_gazette_rule.md`.
`seats` writes the county seats in `geocode_onsets.py`'s input shape; `test` joins its output to the 1872 rail network,
runs the void control against `data/gazette_towns.yaml`, fits both frozen models and prints the verdict.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.diffusion.county_gazette seats|test PROBE_DIR
"""

import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import yaml

from cholera_diffusion.diffusion.build_diffusion import (
    ON_RAIL_KM,
    OPEN_BY,
    RAIL_KINDS,
    hav,
    nearest,
    rail_graph,
    year,
)
from cholera_diffusion.diffusion.fit_covariates import ols, report

DAY0 = date(1872, 12, 1)
TOWN_LINE = (99.933, 0.275)  # the 99-town simple fit the rule names: intercept days, slope days per km
LATE_DAYS = 7  # a county onset this much later than its earliest dated town fails the control
VOID_SHARE = 0.20
NOT_FITTED = {"Military Frontier"}


def _counties(root: Path) -> list[dict]:
    return yaml.safe_load((root / "data/gazette_counties.yaml").read_text())


def seats(root: Path) -> None:
    """Write the county seats as settlement rows for `geocode_onsets.py`."""
    out = root / "out/county_seats_query.tsv"
    with out.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["place", "county", "level"])
        for c in _counties(root):
            if c["seat"]:
                w.writerow([c["seat"], c["county"], "settlement"])
    print(f"✓ wrote {out}")


def _control(counties: list[dict], *, towns: list[dict]) -> bool:
    earliest: dict[str, date] = {}
    for t in towns:
        if t["onset"]:
            earliest[t["county"]] = min(t["onset"], earliest.get(t["county"], t["onset"]))
    pairs = [
        (c["county"], c["onset"], earliest[c["county"]]) for c in counties if c["onset"] and c["county"] in earliest
    ]
    late = [(name, (onset - town).days) for name, onset, town in pairs if (onset - town).days > LATE_DAYS]
    share = len(late) / len(pairs)
    print(f"control: {len(late)}/{len(pairs)} counties ({share:.0%}) onset > {LATE_DAYS} days after their first town")
    for name, lag in late:
        print(f"    late: {name} by {lag} days")
    return share <= VOID_SHARE


def test(root: Path) -> None:
    """Run the frozen county test and print the control, both fits and the verdict."""
    counties = _counties(root)
    towns = yaml.safe_load((root / "data/gazette_towns.yaml").read_text())
    if not _control(counties, towns=towns):
        print("verdict: VOID (the control failed)")
        return
    with (root / "out/county_seats.tsv").open(newline="") as f:
        geo = {(r["place"], r["county"]): r for r in csv.DictReader(f, delimiter="\t") if r["status"] in ("ok", "hand")}
    with (root / "out/places_1873.tsv").open(newline="") as f:
        seed = next(r for r in csv.DictReader(f, delimiter="\t") if r["place"] == "Munkács")
    seed_point = (float(seed["lat"]), float(seed["lon"]))
    rail = [
        w
        for w in json.loads((root / "dl/data/ohm_rail.json").read_text())["elements"]
        if w["tags"].get("railway") in RAIL_KINDS
        and (y := year(w["tags"], "start_date"))
        and y <= OPEN_BY
        and (not (e := year(w["tags"], "end_date")) or e > OPEN_BY)
    ]
    nodes = list(rail_graph(rail))
    rows = []
    for c in counties:
        if not c["onset"] or c["county"] in NOT_FITTED:
            continue
        g = geo.get((c["seat"], c["county"]))
        if g is None:
            print(f"    unplaced: {c['county']} ({c['seat']})")
            continue
        point = (float(g["lat"]), float(g["lon"]))
        _, rail_km = nearest(nodes, point=point)
        rows.append((c["county"], (c["onset"] - DAY0).days, hav(point, b=seed_point), float(rail_km <= ON_RAIL_KM)))
    for name, day, km, on_rail in sorted(rows, key=lambda r: r[2]):
        print(f"    {name:<24} day {day:+5d}  km {km:6.1f}  rail {int(on_rail)}")
    day = np.array([r[1] for r in rows], dtype=float)
    km = np.array([r[2] for r in rows])
    on_rail = np.array([r[3] for r in rows])
    simple = ols(day, x=km[:, None], labels=["gc_km_seed"])
    report("simple   day ~ km", rows=simple, n=len(day))
    report(
        "rail     day ~ km + seat_rail",
        rows=ols(day, x=np.column_stack([km, on_rail]), labels=["gc_km_seed", "seat_rail"]),
        n=len(day),
    )
    residual = day - (TOWN_LINE[0] + TOWN_LINE[1] * km)
    print(f"mean residual against the 99-town line: {residual.mean():+.1f} days")
    _, slope, p = simple[1]
    print(f"verdict: {'PASS' if slope > 0 and p < 0.05 else 'FAIL'} (slope {slope:+.3f} days per km, p={p:.4f})")


if __name__ == "__main__":
    {"seats": seats, "test": test}[sys.argv[1]](Path(sys.argv[2]))
