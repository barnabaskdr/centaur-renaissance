"""Rerun the repeat test with Tycho and Hevelius pooled into one group, and print residual correlations between
catalogues on shared stars; rules are frozen in probe.md."""

from itertools import combinations

import numpy as np

from star_fading.ranking.catalogue_outliers import table
from star_fading.ranking.four_group_repeats import GROUPS, TRIALS, fit, repeats, top

POOLS = {"almagest": ["almagest"], "tycho+hevelius": ["tycho", "hevelius"], "wilhelm": ["wilhelm"]}


def main() -> None:
    """Print the pooled repeat test and the residual correlations between catalogues."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    fits = {s[0]: fit(spec=s, colour=colour) for specs in GROUPS.values() for s in specs}
    members = {p: [s[0] for g in gs for s in GROUPS[g]] for p, gs in POOLS.items()}
    for a, b in combinations(fits, 2):
        ra, rb = (dict(zip(fits[n][0], fits[n][1], strict=True)) for n in (a, b))
        shared = sorted(set(ra) & set(rb))
        r = np.corrcoef([ra[h] for h in shared], [rb[h] for h in shared])[0, 1]
        print(f"residual correlation {a} × {b}: r = {r:+.2f} on {len(shared)} stars")
    flags = {p: set().union(*(top(*fits[n]) for n in ns)) for p, ns in members.items()}
    observed = repeats(flags)
    rng = np.random.default_rng(seed=0)
    null = []
    for _ in range(TRIALS):
        shuffled = {"almagest": flags["almagest"]}
        for p in ("tycho+hevelius", "wilhelm"):
            shuffled[p] = set().union(
                *(top(hip=fits[n][0], resid=rng.permutation(fits[n][1]), near=fits[n][2]) for n in members[p])
            )
        null.append(len(repeats(shuffled)))
    null = np.array(null)
    p = (np.sum(null >= len(observed)) + 1) / (TRIALS + 1)
    detail = {h: [g for g in flags if h in flags[g]] for h in sorted(observed)}
    print(f"pooled repeats: {len(observed)} {detail}; shuffled mean {null.mean():.2f}; p = {p:.4f}")


if __name__ == "__main__":
    main()
