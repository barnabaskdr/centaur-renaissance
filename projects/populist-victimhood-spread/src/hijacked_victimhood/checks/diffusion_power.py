"""Diffusion-design power check under the rule frozen in probe.md: simulated power of a quarterly lead-lag test of
Orbán's strict HV share on Trump's previous-quarter share, using only quarter sample sizes and Trump's own series,
never Orbán's labels. Arguments: none"""

import json
import math
import random
import statistics
from pathlib import Path

from hijacked_victimhood.census.orban_pilot import SEED, _quarter

BETA, BASE, SIMS, LINE = 0.5, 0.41, 2000, 0.8


def _shares(sets: tuple[str, ...]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for s in sets:
        lab = {
            j["slug"]: j["hv"] for j in map(json.loads, Path(f"out/{s}_strict_claude.jsonl").read_text().splitlines())
        }
        for r in map(json.loads, Path(f"out/{s}_sample.jsonl").read_text().splitlines()):
            if r["slug"] in lab:
                out.setdefault(_quarter(r["date"]), []).append(lab[r["slug"]])
    return out


def _next(q: str) -> str:
    y, k = int(q[:4]), int(q[5])
    return f"{y + k // 4}Q{k % 4 + 1}"


def _power(pairs: list[tuple[float, int]], *, rng: random.Random) -> float:
    xm = statistics.fmean(x for x, _ in pairs)
    sxx = sum((x - xm) ** 2 for x, _ in pairs)
    hits = 0
    for _ in range(SIMS):
        ys = [sum(rng.random() < BASE + BETA * (x - xm) for _ in range(n)) / n for x, n in pairs]
        ym = statistics.fmean(ys)
        b = sum((x - xm) * (y - ym) for (x, _), y in zip(pairs, ys, strict=True)) / sxx
        resid = [y - ym - b * (x - xm) for (x, _), y in zip(pairs, ys, strict=True)]
        se = math.sqrt(sum(e * e for e in resid) / (len(pairs) - 2) / sxx)
        hits += b / se > 1.645
    return hits / SIMS


def main() -> None:
    """Print the overlap, its power, and the overlapping quarters needed at 20 Orbán speeches each."""
    trump, orban = _shares(("trump", "trump_held")), _shares(("pilot", "held"))
    pairs = [(sum(trump[q]) / len(trump[q]), len(orban[_next(q)])) for q in sorted(trump) if _next(q) in orban]
    sd = statistics.pstdev(x for x, _ in pairs)
    print(f"overlapping quarter pairs: {len(pairs)}; Orbán speeches in them {sum(n for _, n in pairs)}; "
          f"Trump lagged share SD {sd:.3f}")  # fmt: skip
    rng = random.Random(SEED)
    p = _power(pairs, rng=rng)
    print(f"power at beta {BETA}, one-sided 0.05: {p:.2f} (line {LINE}: {p >= LINE})")
    xs = [x for x, _ in pairs]
    for k in (12, 20, 32):
        sim = [(xs[i % len(xs)], 20) for i in range(k)]
        print(f"  {k} overlapping quarters at 20 Orbán speeches each: power {_power(sim, rng=rng):.2f}")


if __name__ == "__main__":
    main()
