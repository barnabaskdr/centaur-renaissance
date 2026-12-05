"""Run probe.md's frozen R13: do press incidents track town seats, and close margins on the widened vote-count set?
Reuses nationality_margin_test.py's join and two-sided permutation; town seats are districts whose r12_nationality.tsv
unit is a town."""

import csv
import random

from ballot_violence.analysis.contested_seats_test import _line
from ballot_violence.analysis.nationality_margin_test import OUT, ROUNDS, _perm2, _units

SEED, LINE, ALPHA, COVER, CLOSE = 20261124, 0.15, 0.05, 0.80, 0.10


def _towns() -> set[str]:
    rows = csv.DictReader((OUT / "r12_nationality.tsv").open(), delimiter="\t")
    return {r["district"] for r in rows if r["unit"].endswith(("tjv.", "rtv."))}


def main() -> None:
    """Print R13's incident shares and permutation p for town seats and close margins."""
    towns, rounds = _towns(), {}
    for r in csv.DictReader((OUT / "r10_contests.tsv").open(), delimiter="\t"):
        rounds[(r["district"], int(r["year"]))] = r["round"]
    units = [
        {**u, "town": u["district"] in towns, "r13": "R13" in rounds[(u["district"], u["year"])]} for u in _units()
    ]
    con = [u for u in units if u["contested"] == "yes"]
    rng = random.Random(SEED)
    print(f"shuffles {ROUNDS}; contested units {len(con)}; town seats among them {sum(u['town'] for u in con)}")
    obs, p = _perm2(con, split="town", rng=rng)
    print(
        "1. town " + _line("town vs rural seat, contested", units=con, split="town", key="inc") + f", p {p:.4f}", end=""
    )
    print(f"; pass {abs(obs) >= LINE and p < ALPHA}")
    mar = [{**u, "close": u["margin"] <= CLOSE} for u in con if u["margin"] is not None]
    cover = len(mar) >= COVER * len(con)
    print(f"coverage: margin known for {len(mar)} of {len(con)} contested (line {COVER:.0%}): {cover}")
    obs, p = _perm2(mar, split="close", rng=rng)
    print(
        "2. margin " + _line(f"margin <={CLOSE:.0%} vs wider", units=mar, split="close", key="inc") + f", p {p:.4f}",
        end="",
    )
    print(f"; pass {cover and abs(obs) >= LINE and p < ALPHA}")
    new = [u for u in mar if u["r13"]]
    print("   beside, R13-coded units alone: " + _line("close vs wide", units=new, split="close", key="inc"))
    for y in (1896, 1905):
        print(
            f"   beside, {y}: "
            + _line("town vs rural", units=[u for u in con if u["year"] == y], split="town", key="inc")
        )


if __name__ == "__main__":
    main()
