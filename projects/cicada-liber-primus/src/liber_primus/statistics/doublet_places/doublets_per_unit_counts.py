"""Round #204: are doublets per sentence and per line underdispersed, as choosing the best of N key offsets per unit
predicts? The statistic is the number of units holding two or more doublets, against random placements of the same
doublets over the within-unit pairs; plants take each unit's minimum over N binomial draws.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.doublets_per_unit_counts
"""

import re
import sys
import time
from math import comb

import numpy as np

from liber_primus.core import gematria as lp

DRAWS, LEVEL, PLANTS, GATE = 20_000, 0.005, 10, 8
BREAKS = {"sentences": r"[.$]", "lines": r"[/%$]"}


def units(kind: str) -> list[np.ndarray]:
    """Return the unsolved segments' units of one kind as rune arrays, from the iddqd master's marks."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    segs = text[text.index("\n\n", text.index("Page")) :].split("$")[:-1]
    out = []
    for i in lp.UNSOLVED:
        for part in re.split(BREAKS[kind], segs[i]):
            r = np.array([lp.IDX[c] for c in part if c in lp.IDX], dtype=np.int64)
            if len(r) >= 2:
                out.append(r)
    return out


def multi(pos: np.ndarray, edges: np.ndarray) -> int:
    """Return the number of units holding two or more of the doublet positions."""
    return int((np.bincount(np.searchsorted(edges, pos, side="right"), minlength=len(edges)) >= 2).sum())


def pvalue(observed: int, k: int, edges: np.ndarray, rng: np.random.Generator) -> float:
    """Return the share of random placements with at most as many multi-doublet units as observed."""
    total = int(edges[-1])
    null = np.array([multi(pos=rng.choice(total, size=k, replace=False), edges=edges) for _ in range(DRAWS)])
    return float((null <= observed).mean())


def expected_min(m: int, *, n: int) -> float:
    """Return the expected unit minimum over n binomial draws of m pairs at rate 1/N."""
    pmf = np.array([comb(m, j) * (1 / lp.N) ** j * (1 - 1 / lp.N) ** (m - j) for j in range(min(m, 60) + 1)])
    tail = pmf[::-1].cumsum()[::-1]
    return float((tail[1:] ** n).sum())


def main() -> None:
    """Test doublet underdispersion per sentence and line against random placements and plants."""
    rng = np.random.default_rng(204)
    t = time.time()
    print(f"python {sys.version.split()[0]}; draws {DRAWS}; level {LEVEL}", flush=True)
    for kind in BREAKS:
        us = units(kind=kind)
        sizes = np.array([len(u) - 1 for u in us])
        edges = sizes.cumsum()
        counts = np.array([int((u[1:] == u[:-1]).sum()) for u in us])
        k = int(counts.sum())
        observed = int((counts >= 2).sum())
        vmr = float(counts.var() / counts.mean())
        p = pvalue(observed=observed, k=k, edges=edges, rng=rng)
        print(
            f"{kind}: units {len(us)}, pairs {int(edges[-1])}, mean pairs {sizes.mean():.1f}, doublets {k}; "
            f"units with 2+ {observed}; variance/mean {vmr:.3f}; p {p:.4f} ({time.time() - t:.0f} s)",
            flush=True,
        )
        n = next(n for n in range(1, 200) if sum(expected_min(m=int(m), n=n) for m in sizes) <= k)
        found = 0
        for j in range(PLANTS):
            pc = np.array([rng.binomial(n=sizes, p=1 / lp.N) for _ in range(n)]).min(axis=0)
            pos = np.concatenate(
                [edges[u] - sizes[u] + rng.choice(sizes[u], size=c, replace=False) for u, c in enumerate(pc) if c]
            )
            pp = pvalue(observed=multi(pos=pos, edges=edges), k=len(pos), edges=edges, rng=rng)
            found += pp < LEVEL
            print(f"   plant {j} (best of {n}): doublets {len(pos)}, units with 2+ {int((pc >= 2).sum())}, p {pp:.4f}")
        gate = found >= GATE
        print(
            f"   {kind}: control {found} of {PLANTS}; gate {'passed' if gate else 'void'}; "
            f"{'HIT' if gate and p < LEVEL else 'no hit'}",
            flush=True,
        )
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
