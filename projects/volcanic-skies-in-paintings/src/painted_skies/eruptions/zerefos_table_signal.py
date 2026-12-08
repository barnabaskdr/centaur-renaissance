"""Eruption signal inside Zerefos et al. 2007's own Table B1, frozen in probe.md before it runs: their log R/G in
pooled_eruptions.py's after windows minus before windows, pooled over the six eruptions, labels shuffled within
eruption.
Arguments: TABLE_CSV"""

import csv
import sys
from pathlib import Path

import numpy as np

from painted_skies.eruptions.pooled_eruptions import EVENTS

MIN_AFTER, ALPHA, PERMS, SEED = 10, 0.05, 10000, 20261124


def main() -> None:
    """Print per-eruption counts and the pooled after-minus-before mean log R/G with its one-sided permutation p."""
    with Path(sys.argv[1]).open() as fh:
        table = [(int(r["year"]), np.log(float(r["rg"]))) for r in csv.DictReader(fh)]
    groups = []
    for name, (before, after, _) in EVENTS.items():
        b = [v for y, v in table if before[0] <= y <= before[1]]
        a = [v for y, v in table if after[0] <= y <= after[1]]
        print(f"{name}: before {len(b)}, after {len(a)}")
        if a and b:
            groups.append((np.array(a + b), len(a)))
    n_after = sum(k for _, k in groups)

    def stat(gs: list[tuple[np.ndarray, int]]) -> float:
        return float(np.concatenate([v[:k] for v, k in gs]).mean() - np.concatenate([v[k:] for v, k in gs]).mean())

    if n_after < MIN_AFTER:
        print(f"after-window paintings {n_after}: VOID (under {MIN_AFTER})")
        return
    obs = stat(groups)
    rng = np.random.default_rng(SEED)
    null = np.array([stat([(rng.permutation(v), k) for v, k in groups]) for _ in range(PERMS)])
    p = float((null >= obs).mean())
    print(f"after-window paintings {n_after}; after minus before {obs:+.4f} log R/G, one-sided p {p:.4f} -> "
          f"{'SIGNAL IN THEIR PICKS' if p < ALPHA else 'NO SIGNAL IN THEIR PICKS'}")  # fmt: skip


if __name__ == "__main__":
    main()
