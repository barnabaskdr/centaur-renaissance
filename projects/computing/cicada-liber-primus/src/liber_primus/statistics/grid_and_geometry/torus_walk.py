"""Round #259: the unsolved runes on a 5x6 or 6x5 torus in Gematria order, the counts of non-zero step vectors between
adjacent runes by chi-square against difference-permuted copies, with a DIVINITY grid-walk plant per layout.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.torus_walk
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

LAYOUTS, NULLS, Q = ((5, 6), (6, 5)), 200, 0.995
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]


def vectors(segs: list[list[int]], rows: int, cols: int) -> np.ndarray:
    """Count the step vectors between adjacent runes on a rows by cols torus."""
    n = np.zeros(rows * cols, dtype=float)
    for c in segs:
        a = np.array(c)
        dr = (a[1:] // cols - a[:-1] // cols) % rows
        dc = (a[1:] % cols - a[:-1] % cols) % cols
        n += np.bincount(dr * cols + dc, minlength=rows * cols)
    return n[1:]


def walk(plain: list[int], key: list[int], rows: int, cols: int) -> list[int]:
    """Generate a DIVINITY grid walk on the torus from plaintext and a key."""
    moves = [(v // cols, v % cols) for v in range(1, rows * cols)]
    cell, out = 0, []
    for i, p in enumerate(plain):
        dr, dc = moves[(p + key[i % len(key)]) % len(moves)]
        while True:
            cell = ((cell // cols + dr) % rows) * cols + (cell % cols + dc) % cols
            if cell < lp.N:
                break
        out.append(cell)
    return out


def test(segs: list[list[int]], rows: int, cols: int, rng: np.random.Generator) -> tuple[float, float]:
    """Return the chi-square of the step counts against difference-permuted copies."""
    null = np.array(
        [vectors(segs=[dshuffle(np.array(c), rng=rng) for c in segs], rows=rows, cols=cols) for _ in range(NULLS)]
    )
    mean = null.mean(axis=0)
    real = float(((vectors(segs=segs, rows=rows, cols=cols) - mean) ** 2 / mean).sum())
    return real, float(np.quantile(((null - mean) ** 2 / mean).sum(axis=1), Q))


def main() -> None:
    """Test every torus layout and its plant."""
    rng = np.random.default_rng(259)
    segs = [[r for w in lp.segments()[i][0] for r in w] for i in lp.UNSOLVED]
    print(f"python {sys.version.split()[0]}; runes {sum(map(len, segs))}; nulls {NULLS}", flush=True)
    hits = []
    for rows, cols in LAYOUTS:
        plant = walk(plain=PLAIN[3], key=runes("DIVINITY"), rows=rows, cols=cols)
        pc, pl = test(segs=[plant], rows=rows, cols=cols, rng=rng)
        real, line = test(segs=segs, rows=rows, cols=cols, rng=rng)
        hits.append(real > line)
        print(f"   {rows}x{cols}: control chi-square {pc:.1f} against line {pl:.1f}, passes {pc > pl}")
        print(f"#259 {rows}x{cols} grid walk: real chi-square {real:.1f} against line {line:.1f}; above {real > line}")
    print(f"#259 lead {any(hits)}")


if __name__ == "__main__":
    main()
