"""Round #498: a doublet check written as a substring test on Latin values would also refuse T after TH, E after EO and
the like. T counts adjacent cipher pairs in those ordered cells; difference-permuted text is the null.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.substring_check_refusals
"""

import os

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

N, DRAWS, PLANTS, RATES = lp.N, 2_000, 400, (0.81, 0.25)
CELLS = np.zeros((N, N), bool)
for a in range(N):
    for b in range(N):
        CELLS[a, b] = a != b and (lp.LATIN[a] in lp.LATIN[b] or lp.LATIN[b] in lp.LATIN[a])


def text() -> list[list[int]]:
    """Return the unsolved segments as rune lists."""
    return [[r for w in lp.segments()[i][0] for r in w] for i in lp.UNSOLVED]


def count(seg: list[list[int]]) -> int:
    """Return the number of adjacent cipher pairs falling in the refusal cells."""
    return sum(int(CELLS[np.array(c[:-1]), np.array(c[1:])].sum()) for c in seg)


def plant(lengths: list[int], rate: float, rng: np.random.Generator) -> list[list[int]]:
    """A flat chain that refuses a doublet at 0.81 and a substring pair at the given rate."""
    out = []
    for ln in lengths:
        c = [int(rng.integers(N))]
        while len(c) < ln:
            r = int(rng.integers(N))
            if (r == c[-1] and rng.random() < 0.81) or (CELLS[c[-1], r] and rng.random() < rate):
                continue
            c.append(r)
        out.append(c)
    return out


def main() -> None:
    """Count refused-cell pairs in the unsolved text and in difference-permuted nulls."""
    seg = text()
    print(
        f"cells {int(CELLS.sum())}: {[lp.LATIN[a] + '/' + lp.LATIN[b] for a, b in zip(*np.nonzero(CELLS), strict=False) if a < b]}"
    )
    rng = np.random.default_rng(498)
    null = np.sort([count([dshuffle(c, rng=rng) for c in seg]) for _ in range(DRAWS)])
    line = int(null[int(0.01 * DRAWS)])
    print(f"null T mean {null.mean():.1f}, sd {null.std():.1f}, 1% line {line}", flush=True)
    for rate in RATES:
        p = np.array([count(plant([len(c) for c in seg], rate, rng)) for _ in range(PLANTS)])
        print(f"plant refusing at {rate}: T mean {p.mean():.1f}, power {(p < line).mean():.3f}", flush=True)
    if not os.environ.get("CONTROLS_ONLY"):
        real = count(seg)
        print(f"#498 real T {real}, line {line}, p {(null <= real).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
