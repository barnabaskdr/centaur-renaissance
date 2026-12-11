"""Round #248: #246's within-line coincidence over pairs at gaps of 2 or more, so the doublet deficit does not drive
it, against #246's within-page shuffles and its per-line plant.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.line_gap_coincidence
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.grid_and_geometry import page_grid_differences as g


def r2(pg: list[list[np.ndarray]]) -> float:
    """Count same-rune pairs at gaps of 2 or more within each line, excluding doublets."""
    same = total = 0
    for lines in pg:
        for ln in lines:
            n = np.bincount(ln, minlength=lp.N)
            same += int((n * (n - 1)).sum()) - 2 * int((ln[1:] == ln[:-1]).sum())
            total += len(ln) * (len(ln) - 1) - 2 * (len(ln) - 1)
    return same / total


def main() -> None:
    """Compare the real pair count with within-page shuffles and the per-line plant."""
    rng = np.random.default_rng(248)
    pg = g.pages()
    real = r2(pg=pg)
    nulls = [r2(pg=g.shuffle(pg=pg, rng=rng)) for _ in range(g.NULLS)]
    mu, sd = float(np.mean(nulls)), float(np.std(nulls))
    zc = (r2(pg=g.plant(pg=pg, form="R", rng=rng)) - mu) / sd
    print(f"python {sys.version.split()[0]}; pages {len(pg)}; lines {sum(map(len, pg))}")
    print(f"control R2: z {zc:+.2f}; passes {zc > g.LINE}")
    z = (real - mu) / sd
    print(f"R2: real {real:.5f}, null mean {mu:.5f} sd {sd:.5f}, z {z:+.2f}; past the line {z > g.LINE}")


if __name__ == "__main__":
    main()
