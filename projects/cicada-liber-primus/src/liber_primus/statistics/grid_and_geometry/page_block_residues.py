"""Round #201: the doublets' positions mod n (2-12) counted from each page start, as the largest count in any one
residue, against 20,000 random sets of within-page pairs; plants move half the doublets to the join residue.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.page_block_residues
"""

import sys
import time

import numpy as np

from liber_primus.core import gematria as lp

NS, DRAWS, PLANTS, GATE, ALPHA = range(2, 13), 20_000, 10, 8, 0.01 / 11


def pages() -> list[np.ndarray]:
    """Return each unsolved page's runes in order, from the iddqd master's '%' page marks."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :]
    segs = body.split("$")[:-1]
    return [
        np.array([lp.IDX[c] for c in page if c in lp.IDX])
        for i in lp.UNSOLVED
        for page in segs[i].split("%")
        if any(c in lp.IDX for c in page)
    ]


def maxcount(pos: np.ndarray, *, n: int) -> np.ndarray:
    """Return the largest residue count for each row of a (m, k) array of offsets from the page start."""
    r = pos % n
    return np.stack([(r == j).sum(axis=1) for j in range(n)], axis=1).max(axis=1)


def main() -> None:
    """Count doublets per residue mod 2-12 and compare with random within-page pairs and plants."""
    rng = np.random.default_rng(201)
    t = time.time()
    pg = pages()
    valid = np.concatenate([np.arange(1, len(p)) for p in pg])
    dbl = np.concatenate([np.arange(1, len(p))[p[1:] == p[:-1]] for p in pg])
    print(f"python {sys.version.split()[0]}; pages {len(pg)}; runes {sum(map(len, pg))}; pairs {len(valid)}")
    print(f"doublets within pages {len(dbl)}")
    draws = np.stack([rng.choice(valid, size=len(dbl), replace=False) for _ in range(DRAWS)])
    null = {n: maxcount(pos=draws, n=n) for n in NS}

    def pvals(pos: np.ndarray) -> dict[int, float]:
        return {n: float((null[n] >= maxcount(pos=pos[None, :], n=n)[0]).mean()) for n in NS}

    real = pvals(pos=dbl)
    for n in NS:
        r = np.bincount(dbl % n, minlength=n)
        print(f"   n {n}: residue counts {r.tolist()}; p {real[n]:.4f}")
    found = 0
    for _ in range(PLANTS):
        n = int(rng.integers(2, 13))
        pos = dbl.copy()
        move = rng.choice(len(pos), size=len(pos) // 2, replace=False)
        pos[move] = pos[move] - pos[move] % n + n
        p = pvals(pos=pos)[n]
        found += p < ALPHA
        print(f"   control n {n}: p {p:.5f}", flush=True)
    gate = found >= GATE
    hits = [n for n, p in real.items() if p < ALPHA]
    print(f"power gate: {found} of {PLANTS}; {'passed' if gate else 'void'}")
    print(
        f"hits: {(hits if gate else 'gate failed') or 'none'}; smallest p {min(real.values()):.4f}; {time.time() - t:.0f} s"
    )


if __name__ == "__main__":
    main()
