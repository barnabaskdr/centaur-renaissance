"""Post-hoc dependence check the 2026-12-07 referee round asked for: each frozen run's per-quake rows (fired, share of
its control windows firing), declustered by keeping the largest quake within 2,000 km and 30 days, then resampled in
30-day date blocks so quakes and windows sharing solar days move together; prints gap, one-sided P and 95% upper bound.
N4+qN is noto_block_bootstrap.py's, as confirm_c_quiet.csv is cut short. Run from the probe folder."""

import csv
import datetime as dt
from pathlib import Path

import numpy as np

from quake_precursors.heldout.local_condition import _gc

NEAR_KM, NEAR_DAYS, BLOCK_DAYS, BOOT, SEED = 2000, 30, 30, 10000, 20261208
CATALOGUES = [Path("dl/confirm/usgs_m7_heldout.csv"), Path("dl/confirm/usgs_m6.csv")]
TARGET_FROM = dt.date(2025, 1, 1)
# The frozen scripts read input dates shifted by these days (e_heldout.log, confirm_run.py FROZEN_D0 - FIRST).
SETS = {
    "held-out hourly 2014-2022": ("out/e_hourly_b_rules.csv", 2920, ["R1+q"]),
    "held-out 2-hourly 1998-2014": ("out/e_held_b_rules.csv", 8969, ["R1+q"]),
    "confirmatory 2025-2026": ("out/confirm_b_rules.csv", 2920, ["R1+q", "R4", "R4+q", "S4", "S4+q"]),
}


def _catalogue() -> dict[dt.datetime, tuple[float, float]]:
    out = {}
    for path in CATALOGUES:
        with path.open() as f:
            for r in csv.DictReader(f):
                when = dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00"))
                out[when] = (float(r["latitude"]), float(r["longitude"]))
    return out


def _rows(*, path: str, shift: int, rules: list[str], cat: dict) -> list[dict]:
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            when = dt.datetime.fromisoformat(r["time"]) - dt.timedelta(days=shift)
            day, (lat, lon) = when.date(), cat[when]
            if "confirm" in path and (day < TARGET_FROM or (day.year == 2025 and float(r["mag"]) >= 7)):
                continue
            pairs = {k: (float(r[k]), float(r[f"ctrl_{k}"])) for k in rules}
            rows.append({"day": day, "lat": lat, "lon": lon, "mag": float(r["mag"]), **pairs})
    return rows


def _decluster(rows: list[dict]) -> list[dict]:
    kept, dropped = [], set()
    for i in sorted(range(len(rows)), key=lambda j: (-rows[j]["mag"], rows[j]["day"])):
        if i in dropped:
            continue
        kept.append(rows[i])
        a = rows[i]
        dropped |= {
            j for j, b in enumerate(rows)
            if abs((b["day"] - a["day"]).days) <= NEAR_DAYS and _gc(a["lat"], b=a["lon"], c=b["lat"], d=b["lon"]) <= NEAR_KM
        }  # fmt: skip
    return sorted(kept, key=lambda r: r["day"])


def _boot(rows: list[dict], *, rule: str) -> tuple[float, float, float, int]:
    ev = np.array([r[rule][0] for r in rows])
    ct = np.array([r[rule][1] for r in rows])
    start = min(r["day"] for r in rows)
    block = np.array([(r["day"] - start).days // BLOCK_DAYS for r in rows])
    groups = [np.flatnonzero(block == b) for b in np.unique(block)]
    rng = np.random.default_rng(SEED)
    gaps = np.empty(BOOT)
    for k in range(BOOT):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        gaps[k] = ev[idx].mean() - ct[idx].mean()
    gap = float(ev.mean() - ct.mean())
    p = float((np.sum(gaps - gap >= gap) + 1) / (BOOT + 1))
    return gap, p, float(np.percentile(gaps, 95)), len(groups)


def main() -> None:
    """Print each set's full and declustered block-bootstrap lines."""
    cat = _catalogue()
    for name, (path, shift, rules) in SETS.items():
        rows = _rows(path=path, shift=shift, rules=rules, cat=cat)
        for label, sub in (("all", rows), ("declustered", _decluster(rows))):
            for rule in rules:
                gap, p, hi, nb = _boot(sub, rule=rule)
                hits = int(sum(r[rule][0] for r in sub))
                ctrl = np.mean([r[rule][1] for r in sub])
                print(f"{name} | {label} | {rule}: {hits}/{len(sub)} = {hits / len(sub):.3f}, controls {ctrl:.3f}, "
                      f"gap {gap:+.3f}, {nb} blocks, block P {p:.3g}, 95% upper bound {hi:+.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
