"""Sunset-sky colour test, frozen in probe.md before it runs: pooled_eruptions.py's six eruptions, only landscapes
the frozen zero-shot classifier calls sunset skies, after-window mean sky log R/G minus before-window, labels
shuffled within eruption, the statistic zerefos_table_signal.py applied to Zerefos et al.'s picks.
Arguments: none   (from the probe folder)"""

import json

import numpy as np

from painted_skies.eruptions.pooled_eruptions import EVENTS
from painted_skies.eruptions.within_painter import load
from painted_skies.measure.sunset_classifier import OUT

CUT = 0.345  # sunset_classifier.py's frozen sunset cut from the Tambora hand check
MIN_AFTER, ALPHA, PERMS, SEED = 30, 0.05, 10000, 20261124
INJECT = (0.01, 0.02, 0.05, 0.17)  # log R/G added to after-window skies; 0.17 is Zerefos's own after-minus-before


def stat(groups: list[tuple[np.ndarray, int]]) -> float:
    """Pooled after mean minus before mean; each array holds its after values first."""
    return float(np.concatenate([v[:k] for v, k in groups]).mean() - np.concatenate([v[k:] for v, k in groups]).mean())


def perm_p(groups: list[tuple[np.ndarray, int]]) -> float:
    """One-sided p with before and after labels shuffled within each eruption."""
    rng = np.random.default_rng(SEED)
    null = np.array([stat([(rng.permutation(v), k) for v, k in groups]) for _ in range(PERMS)])
    return float((null >= stat(groups)).mean())


def main() -> None:
    """Print per-eruption sunset counts, the pooled contrast, its p, a placebo contrast and injected reach."""
    p = {}
    for f in [OUT / "scores.jsonl", *sorted(OUT.glob("scores-*.jsonl"))]:
        for r in f.read_text().splitlines():
            row = json.loads(r)
            p[row["q"]] = row["p"]
    data = [(y, r["lrg"]) for q, (y, _, r) in load().items() if p.get(q, 0) >= CUT]
    print(f"sunset landscapes with a sky and one named painter: {len(data)} (scored {len(p)})")
    groups, placebo = [], []
    for name, (before, after, plac) in EVENTS.items():
        b = [v for y, v in data if before[0] <= y <= before[1]]
        a = [v for y, v in data if after[0] <= y <= after[1]]
        c = [v for y, v in data if plac[0] <= y <= plac[1]]
        print(f"  {name}: before {len(b)}, after {len(a)}, placebo {len(c)}")
        if a and b:
            groups.append((np.array(a + b), len(a)))
        if c and b:
            placebo.append((np.array(c + b), len(c)))
    n_after = sum(k for _, k in groups)
    if n_after < MIN_AFTER:
        print(f"after-window sunsets {n_after}: VOID (under {MIN_AFTER})")
        return
    pv = perm_p(groups)
    print(f"after-window sunsets {n_after}; after minus before {stat(groups):+.4f} log R/G, one-sided p {pv:.4f} -> "
          f"{'REDDER AFTER ERUPTIONS' if pv < ALPHA else 'NOT REDDER'}")  # fmt: skip
    print(f"placebo (later years) minus before {stat(placebo):+.4f}, p {perm_p(placebo):.4f}")
    for x in INJECT:
        shifted = [(np.concatenate([v[:k] + x, v[k:]]), k) for v, k in groups]
        print(f"  injected +{x}: p {perm_p(shifted):.4f}")


if __name__ == "__main__":
    main()
