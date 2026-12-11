"""Round #490: a doublet check cut into chunks by a hash of the last runes lets doublets through only after contexts in
a fixed set, so doublets repeat contexts. S counts pairs of doublets with the same preceding 2 or 3 cipher runes.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.hashed_context_chunks
"""

import os

import numpy as np

from liber_primus.core import gematria as lp

DRAWS, PLANTS, SIZES, SHARE = 20_000, 5_000, (2, 3), 0.193


def text() -> list[np.ndarray]:
    """Return the unsolved segments as rune arrays."""
    return [np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED]


def contexts(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Context number before each checked pair that has a full context, and whether that pair is a doublet."""
    ctx, dbl = [], []
    for c in text():
        for i in range(size - 1, len(c) - 1):
            v = 0
            for r in c[i - size + 1 : i + 1]:
                v = v * lp.N + int(r)
            ctx.append(v)
            dbl.append(c[i] == c[i + 1])
    return np.unique(ctx, return_inverse=True)[1], np.array(dbl)


def stat(ids: np.ndarray) -> int:
    """Return the number of doublet pairs sharing the same context id."""
    m = np.bincount(ids)
    return int((m * (m - 1) // 2).sum())


def main() -> None:
    """Compare repeated doublet contexts of size 2 and 3 with random placements of the doublets."""
    rng = np.random.default_rng(490)
    for size in SIZES:
        ctx, dbl = contexts(size)
        n, d, kinds = len(ctx), int(dbl.sum()), int(ctx.max()) + 1
        null = np.sort([stat(ctx[rng.choice(n, d, replace=False)]) for _ in range(DRAWS)])
        line = int(null[int(0.99 * DRAWS)])
        hits = 0
        for _ in range(PLANTS):
            where = np.flatnonzero((rng.random(kinds) < SHARE)[ctx])
            hits += stat(ctx[rng.choice(where, d, replace=False)]) > line
        print(
            f"size {size}: pairs {n}, contexts {kinds}, doublets {d}; flat S {null.mean():.2f}, line {line}", flush=True
        )
        print(f"size {size}: plant share {SHARE}, power {hits / PLANTS:.3f}", flush=True)
        if not os.environ.get("CONTROLS_ONLY"):
            real = stat(ctx[dbl])
            print(f"#490 size {size}: real S {real}, line {line}, one-sided p {(null >= real).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
