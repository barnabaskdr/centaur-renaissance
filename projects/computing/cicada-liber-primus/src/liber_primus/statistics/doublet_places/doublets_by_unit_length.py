"""Round #206: under a best-of-N key offset per unit, survivors sit in the long units more than in proportion to their
pairs. The statistic is the share of doublets in the longest quarter of #204's sentences or lines, against random
placements of the same doublets over the within-unit pairs; #204's plants gate it.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.doublets_by_unit_length
"""

import sys
import time

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_places import doublets_per_unit_counts as r204

DRAWS, LEVEL, PLANTS, GATE = r204.DRAWS, r204.LEVEL, r204.PLANTS, r204.GATE


def share(pos: np.ndarray, edges: np.ndarray, long: np.ndarray) -> float:
    """Return the share of the doublet positions that fall in long units."""
    return float(long[np.searchsorted(edges, pos, side="right")].mean())


def pvalue(observed: float, k: int, edges: np.ndarray, long: np.ndarray, rng: np.random.Generator) -> float:
    """Return the share of random placements at least as concentrated in long units as observed."""
    total = int(edges[-1])
    null = np.array([share(pos=rng.choice(total, size=k, replace=False), edges=edges, long=long) for _ in range(DRAWS)])
    return float((null >= observed).mean())


def main() -> None:
    """Test doublets in the longest quarter of sentences and lines, gated by plants."""
    rng = np.random.default_rng(206)
    t = time.time()
    print(f"python {sys.version.split()[0]}; draws {DRAWS}; level {LEVEL}", flush=True)
    for kind in r204.BREAKS:
        us = r204.units(kind=kind)
        sizes = np.array([len(u) - 1 for u in us])
        edges = sizes.cumsum()
        long = np.zeros(len(us), dtype=bool)
        long[np.argsort(-sizes, kind="stable")[: len(us) // 4]] = True
        pos = np.concatenate([edges[u] - sizes[u] + np.flatnonzero(x[1:] == x[:-1]) for u, x in enumerate(us)])
        observed = share(pos=pos, edges=edges, long=long)
        p = pvalue(observed=observed, k=len(pos), edges=edges, long=long, rng=rng)
        print(
            f"{kind}: units {len(us)}, longest quarter {long.sum()} holding {sizes[long].sum() / edges[-1]:.3f} of "
            f"pairs; doublets {len(pos)}, share in it {observed:.3f}; p {p:.4f} ({time.time() - t:.0f} s)",
            flush=True,
        )
        n = next(n for n in range(1, 200) if sum(r204.expected_min(m=int(m), n=n) for m in sizes) <= len(pos))
        found = 0
        for j in range(PLANTS):
            pc = np.array([rng.binomial(n=sizes, p=1 / lp.N) for _ in range(n)]).min(axis=0)
            pp_pos = np.concatenate(
                [edges[u] - sizes[u] + rng.choice(sizes[u], size=c, replace=False) for u, c in enumerate(pc) if c]
            )
            sp = share(pos=pp_pos, edges=edges, long=long)
            pp = pvalue(observed=sp, k=len(pp_pos), edges=edges, long=long, rng=rng)
            found += pp < LEVEL
            print(f"   plant {j} (best of {n}): doublets {len(pp_pos)}, share in longest quarter {sp:.3f}, p {pp:.4f}")
        gate = found >= GATE
        print(
            f"   {kind}: control {found} of {PLANTS}; gate {'passed' if gate else 'void'}; "
            f"{'HIT' if gate and p < LEVEL else 'no hit'}",
            flush=True,
        )
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
