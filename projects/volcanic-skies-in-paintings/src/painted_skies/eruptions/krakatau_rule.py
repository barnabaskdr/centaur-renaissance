"""Apply the frozen Krakatau rule: sunset-sky counts by window and three-year block, with a one-sided Fisher test.
Arguments: none   (from the probe folder; reads data/landscapes-1873-1898.csv and the run's scores)"""

import csv
import json
from math import comb
from pathlib import Path

CUT = 0.345
SCORES = Path("out/scores-1873-1898.jsonl")
WINDOWS = {"before": (1873, 1882), "after": (1884, 1886), "later": (1887, 1898)}
BLOCKS = [(y, y + 2) for y in (1873, 1876, 1879, 1884, 1887, 1890, 1893, 1896)]


def fisher_greater(a: int, *, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p that row 1 (a of a+b) has the higher share than row 2 (c of c+d)."""
    n1, n2, k = a + b, c + d, a + c
    total = comb(n1 + n2, k)
    return sum(comb(n1, x) * comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / total


def main() -> None:
    """Print sunset-sky counts by window and block and the one-sided Fisher test."""
    with Path("dl/data/landscapes-1873-1898.csv").open() as fh:
        year = {row["p"].rsplit("/", 1)[1]: int(row["y"]) for row in csv.DictReader(fh)}
    scored = [(year[r["q"]], r["p"] >= CUT) for r in map(json.loads, SCORES.read_text().splitlines())]
    print(f"scored: {len(scored)} of {len(year)}")

    def count(lo: int, hi: int) -> tuple[int, int]:
        rows = [s for y, s in scored if lo <= y <= hi]
        return sum(rows), len(rows)

    for name, (lo, hi) in WINDOWS.items():
        k, n = count(lo, hi)
        print(f"{name:7} {lo}–{hi}  {k:4} of {n:5}  {k / n:6.1%}")
    ka, na = count(*WINDOWS["after"])
    kb, nb = count(*WINDOWS["before"])
    p = fisher_greater(ka, b=na - ka, c=kb, d=nb - kb)
    print(f"after vs before, one-sided Fisher p = {p:.4f}")
    shares = {}
    for lo, hi in BLOCKS:
        k, n = count(lo, hi)
        shares[(lo, hi)] = k / n
        print(f"block {lo}–{hi}  {k:4} of {n:5}  {k / n:6.1%}")
    top = max(shares, key=lambda b: shares[b])
    highest = top == WINDOWS["after"]
    higher = ka / na > kb / nb
    print(f"count ≥30: {ka >= 30}; higher: {higher}; p<0.05: {p < 0.05}; highest block: {highest} (top {top})")
    if ka < 30:
        verdict = "kill rule"
    elif not higher:
        verdict = "fail"
    else:
        verdict = "pass" if p < 0.05 and highest else "inconclusive"
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
