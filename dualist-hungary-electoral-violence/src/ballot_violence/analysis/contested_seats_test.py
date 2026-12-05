"""Run probe.md's frozen R10: do press incidents track contested government seats in the 1896 and 1905 pilot?

Joins r10_contests.tsv to the county codes; one-sided permutation p, incident flags shuffled within each election.
Usage: contested_seats_test.py [ROUND] limits the units to one round column value (R11 for the blind replication).
"""

import csv
import random
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "out"
# COVERAGE is a share of units: R11 froze 0.65, R10's 80 of 124.
SEED, ROUNDS, LINE, ALPHA, COVERAGE = 20261122, 10_000, 0.15, 0.05, 0.65


def _codes(year: int) -> dict[str, tuple[bool, bool]]:
    out: dict[str, tuple[bool, bool]] = {}
    for r in csv.DictReader((OUT / f"county_{year}.tsv").open(), delimiter="\t"):
        inc, act = out.get(r["district"], (False, False))
        hit = r["class"] == "incident"
        out[r["district"]] = (inc or hit, act or (hit and r.get("act_or_charge", "") == "act"))
    return out


def _share(units: list[dict], *, key: str) -> float | None:
    return sum(u[key] for u in units) / len(units) if units else None


def _diff(units: list[dict], *, split: str, key: str) -> float | None:
    a = _share([u for u in units if u[split]], key=key)
    b = _share([u for u in units if not u[split]], key=key)
    return None if a is None or b is None else a - b


def _perm(units: list[dict], *, split: str, key: str, rng: random.Random) -> tuple[float, float]:
    obs = _diff(units, split=split, key=key)
    if obs is None:
        raise SystemExit(f"{split}: a group is empty")
    hits = 0
    for _ in range(ROUNDS):
        shuffled = []
        for y in (1896, 1905):
            grp = [u for u in units if u["year"] == y]
            flags = [u[key] for u in grp]
            rng.shuffle(flags)
            shuffled += [{**u, key: f} for u, f in zip(grp, flags, strict=True)]
        hits += (_diff(shuffled, split=split, key=key) or 0) >= obs
    return obs, hits / ROUNDS


def _line(name: str, *, units: list[dict], split: str, key: str) -> str:
    a, b = [u for u in units if u[split]], [u for u in units if not u[split]]
    d = _diff(units, split=split, key=key)
    return (
        f"{name}: {sum(u[key] for u in a)}/{len(a)} vs {sum(u[key] for u in b)}/{len(b)}, "
        f"difference {'n/a' if d is None else f'{d:+.3f}'}"
    )


def main() -> None:
    """Print R10's incident shares and permutation p for contested government seats."""
    codes = {y: _codes(y) for y in (1896, 1905)}
    units = []
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for r in csv.DictReader((OUT / "r10_contests.tsv").open(), delimiter="\t"):
        if only and r.get("round", "") != only:
            continue
        y = int(r["year"])
        inc, act = codes[y][r["district"]]
        w, v = r["winner_votes"], r["runner_votes"]
        margin = (int(w) - int(v)) / (int(w) + int(v)) if w and v else None
        units.append(
            {"year": y, "contested": r["contested"], "gov": r["gov"], "inc": inc, "act": act, "margin": margin}
        )
    known = [u for u in units if u["contested"] != "unknown" and u["gov"] != "unknown"]
    print(
        f"coverage: contested and gov known for {len(known)} of {len(units)} (line {COVERAGE:.0%}): "
        f"{len(known) >= COVERAGE * len(units)}"
    )
    if len(known) < COVERAGE * len(units):
        raise SystemExit("void")
    rng = random.Random(SEED)
    ctl = [{**u, "c": u["contested"] == "yes"} for u in units if u["contested"] != "unknown"]
    obs, p = _perm(ctl, split="c", key="inc", rng=rng)
    print(
        "1. control "
        + _line("contested vs unopposed", units=ctl, split="c", key="inc")
        + f", p {p:.4f}; pass {obs >= LINE}"
    )
    con = [{**u, "g": u["gov"] == "yes"} for u in known if u["contested"] == "yes"]
    obs, p = _perm(con, split="g", key="inc", rng=rng)
    print("2. main " + _line("gov-won vs opposition-won, contested", units=con, split="g", key="inc"), end="")
    print(f", p {p:.4f}; pass {obs >= LINE and p < ALPHA}")
    con05 = [u for u in con if u["year"] == 1905]
    print("   beside, 1905 acts: " + _line("gov-won vs opposition-won", units=con05, split="g", key="act"))
    mar = [{**u, "close": float(u["margin"]) <= 0.10} for u in con if u["margin"] is not None]
    print("   beside, margin <=10% vs wider: " + _line("close vs wide", units=mar, split="close", key="inc"))
    for y in (1896, 1905):
        print(
            f"   beside, {y}: "
            + _line("gov-won vs opposition-won", units=[u for u in con if u["year"] == y], split="g", key="inc")
        )


if __name__ == "__main__":
    main()
