"""Run probe.md's frozen R12: do press incidents track a district's non-Magyar share or a close race?

Joins r10_contests.tsv and r12_nationality.tsv to the county codes; two-sided permutation p, incident flags shuffled
within each election. Margin is (winner - runner) / (winner + runner), as in contested_seats_test.py.
"""

import csv
import random
from pathlib import Path

from ballot_violence.analysis.contested_seats_test import _codes, _diff, _line

OUT = Path(__file__).resolve().parents[3] / "out"
SEED, ROUNDS, LINE, ALPHA, NAT_COVER, MARGIN_COVER, CLOSE = 20261123, 10_000, 0.15, 0.05, 270, 120, 0.10


def _perm2(units: list[dict], *, split: str, rng: random.Random) -> tuple[float, float]:
    obs = _diff(units, split=split, key="inc")
    if obs is None:
        raise SystemExit(f"{split}: a group is empty")
    hits = 0
    for _ in range(ROUNDS):
        shuffled = []
        for y in (1896, 1905):
            grp = [u for u in units if u["year"] == y]
            flags = [u["inc"] for u in grp]
            rng.shuffle(flags)
            shuffled += [{**u, "inc": f} for u, f in zip(grp, flags, strict=True)]
        hits += abs(_diff(shuffled, split=split, key="inc") or 0) >= abs(obs) - 1e-12
    return obs, hits / ROUNDS


def _units() -> list[dict]:
    nat = {}
    for r in csv.DictReader((OUT / "r12_nationality.tsv").open(), delimiter="\t"):
        if r["total"].isdigit() and r["magyar"].isdigit():
            nat[r["district"]] = 1 - int(r["magyar"]) / int(r["total"])
    codes = {y: _codes(y) for y in (1896, 1905)}
    units = []
    for r in csv.DictReader((OUT / "r10_contests.tsv").open(), delimiter="\t"):
        y = int(r["year"])
        w, v = r["winner_votes"], r["runner_votes"]
        units.append(
            {
                "district": r["district"],
                "year": y,
                "contested": r["contested"],
                "inc": codes[y][r["district"]][0],
                "nonmag": nat.get(r["district"]),
                "margin": (int(w) - int(v)) / (int(w) + int(v)) if w and v else None,
            }
        )
    return units


def main() -> None:
    """Print R12's incident shares and permutation p by nationality share and margin."""
    units = _units()
    natk = [{**u, "nm": u["nonmag"] > 0.5} for u in units if u["nonmag"] is not None]
    con = [u for u in natk if u["contested"] == "yes"]
    mar = [{**u, "close": u["margin"] <= CLOSE} for u in units if u["contested"] == "yes" and u["margin"] is not None]
    print(f"coverage: nationality known for {len(natk)} of {len(units)} (line {NAT_COVER}): {len(natk) >= NAT_COVER}")
    print(f"coverage: margin known for {len(mar)} contested units (line {MARGIN_COVER}): {len(mar) >= MARGIN_COVER}")
    rng = random.Random(SEED)
    obs, p = _perm2(con, split="nm", rng=rng)
    ok = len(natk) >= NAT_COVER and abs(obs) >= LINE and p < ALPHA
    print(
        "1. nationality " + _line("non-Magyar vs Magyar majority, contested", units=con, split="nm", key="inc"), end=""
    )
    print(f", p {p:.4f}; pass {ok}")
    obs, p = _perm2(mar, split="close", rng=rng)
    ok = len(mar) >= MARGIN_COVER and abs(obs) >= LINE and p < ALPHA
    print(
        "2. margin " + _line(f"margin <={CLOSE:.0%} vs wider, contested", units=mar, split="close", key="inc"), end=""
    )
    print(f", p {p:.4f}; pass {ok}")
    for y in (1896, 1905):
        print(
            f"   beside, {y}: "
            + _line("non-Magyar vs Magyar", units=[u for u in con if u["year"] == y], split="nm", key="inc")
        )
        print(
            f"   beside, {y}: "
            + _line("close vs wide", units=[u for u in mar if u["year"] == y], split="close", key="inc")
        )
    for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01)):
        g = [u for u in con if lo <= u["nonmag"] < hi]
        print(f"   beside, non-Magyar share {lo:.2f}-{min(hi, 1):.2f}: incidents {sum(u['inc'] for u in g)}/{len(g)}")
    obs, p = _perm2(natk, split="nm", rng=rng)
    print(
        "   beside, all units: "
        + _line("non-Magyar vs Magyar majority", units=natk, split="nm", key="inc")
        + f", p {p:.4f}"
    )


if __name__ == "__main__":
    main()
