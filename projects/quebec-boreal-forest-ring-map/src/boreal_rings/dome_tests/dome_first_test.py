"""Are blind ring calls more frequent at terrain domes than at matched flat sites? Pairs with both chips labelled; the
ring-call share at domes minus at flats, resampled by scan window. Rule and line: docs/cause.md's dome-first freeze of
2026-12-08. Usage, from the data folder: dome_first_test.py LABELS_CSV (the page's download)."""

import csv
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from boreal_rings.labelling.dome_first_page import KEY

BOOT, BOOT_SEED, MIN_CALLS, MIN_WINDOWS = 10_000, 20261216, 10, 20


def main() -> None:
    """Print the pair counts, the share difference with its window-bootstrap interval and the frozen verdict."""
    verdict = {r["chip"]: r["verdict"] for r in csv.DictReader(open(sys.argv[1]))}
    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    for k in json.load(open(KEY)):
        if verdict.get(k["chip"]) in ("ring", "none", "unsure"):
            by_pair[k["pair"]][k["kind"]] = dict(k, ring=verdict[k["chip"]] == "ring")
    pairs = [p for p in by_pair.values() if len(p) == 2]
    win = np.array([int(p["dome"]["window"]) for p in pairs])
    d = np.array([p["dome"]["ring"] for p in pairs], dtype=float)
    f = np.array([p["flat"]["ring"] for p in pairs], dtype=float)
    diff = d.mean() - f.mean()
    ids = np.unique(win)
    rows = {w: np.flatnonzero(win == w) for w in ids}
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.empty(BOOT)
    for b in range(BOOT):
        take = np.concatenate([rows[w] for w in rng.choice(ids, size=len(ids))])
        boot[b] = d[take].mean() - f[take].mean()
    lo = float(np.percentile(boot, 2.5))
    only_d, only_f = int(((d == 1) & (f == 0)).sum()), int(((d == 0) & (f == 1)).sum())
    p = binomtest(only_d, only_d + only_f, 0.5, alternative="greater").pvalue if only_d + only_f else 1.0
    calls = int(d.sum() + f.sum())
    print(f"pairs {len(pairs)} in {len(ids)} windows; ring calls at domes {int(d.sum())}, at flats {int(f.sum())}")
    print(f"share difference {diff:+.3f}, window 95% interval {lo:+.3f} to {np.percentile(boot, 97.5):+.3f}")
    print(
        f"discordant pairs dome-only {only_d}, flat-only {only_f}; exact one-sided P {p:.2g} (reported, not the line)"
    )
    if calls < MIN_CALLS or len(ids) < MIN_WINDOWS:
        print(f"INCONCLUSIVE: {calls} ring calls (floor {MIN_CALLS}), {len(ids)} windows (floor {MIN_WINDOWS})")
    else:
        print("PASS: domes carry more ring calls" if lo > 0 else "FAIL: the interval's lower end is not above 0")


if __name__ == "__main__":
    main()
