"""Round #394: a Jefferson cylinder of n mixed-alphabet discs with a fresh line per block: mutual information between
non-adjacent columns at each block length and alignment, against column shuffles, with planted cylinders for power.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.jefferson_cylinder
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS, units

NS, PLANTS, SHUFFLES, LINE = (5, 6, 7, 8, 10, 12, 15, 20, 25, 30), 20, 30, 4.0


def stat(c: np.ndarray, n: int, at: int) -> float:
    """Pooled mutual information over column pairs at least two apart; the doublet shortage marks adjacent ones."""
    rows = (len(c) - at) // n
    m = c[at : at + rows * n].reshape(rows, n)
    return pooled(m)


def pooled(m: np.ndarray) -> float:
    """Return the mean mutual information between non-adjacent columns of a block matrix."""
    rows, n = m.shape
    marg = np.array([np.bincount(m[:, j], minlength=lp.N) for j in range(n)]) / rows
    total = 0.0
    for a in range(n):
        for b in range(a + 2, n):
            joint = np.bincount(m[:, a] * lp.N + m[:, b], minlength=lp.N * lp.N).reshape(lp.N, lp.N) / rows
            hit = joint > 0
            total += float((joint[hit] * np.log(joint[hit] / np.outer(marg[a], marg[b])[hit])).sum())
    return total


def null(c: np.ndarray, n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Return the mean and sd of the pooled statistic over column shuffles."""
    rows = len(c) // n
    m = c[: rows * n].reshape(rows, n)
    vals = [pooled(np.array([rng.permutation(m[:, j]) for j in range(n)]).T) for _ in range(SHUFFLES)]
    return float(np.mean(vals)), float(np.std(vals))


def plant(plain: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Each block read at a fresh line, the first of the shuffled lines with no doublet inside it."""
    discs = np.array([rng.permutation(lp.N) for _ in range(n)])
    pos = np.argsort(discs, axis=1)
    out = []
    for i in range(0, len(plain) - n + 1, n):
        block = plain[i : i + n]
        where = pos[np.arange(n), block]
        line = discs[np.arange(n), (where + 1) % lp.N]
        for o in rng.permutation(np.arange(1, lp.N)):
            line = discs[np.arange(n), (where + o) % lp.N]
            if not np.any(line[1:] == line[:-1]):
                break
        out.append(line)
    return np.concatenate(out)


def power(item: tuple) -> tuple:
    """Return the null and plant z scores for a block length."""
    n, plain, c, seed = item
    rng = np.random.default_rng(seed)
    mean, sd = null(c, n, rng)
    zs = [(stat(plant(plain, n, rng), n, 0) - mean) / sd for _ in range(PLANTS)]
    return n, mean, sd, zs


def scan(item: tuple) -> tuple:
    """Return the largest alignment z and its offset for a block length."""
    n, c, mean, sd = item
    zs = [(stat(c, n, at) - mean) / sd for at in range(n)]
    return n, max(zs), int(np.argmax(zs))


def main() -> None:
    """Scan block lengths and alignments of the unsolved runes with planted cylinders for power."""
    c = np.array([r for i in lp.UNSOLVED for r in units(TEXTS[i])[0]])
    path = lp.RAW / "gutenberg" / "pg1342.txt"
    ws = spell(path.read_text(encoding="utf-8", errors="ignore"), spelling="cw")
    plain = np.array([r for w in ws for r in w][: len(c)])
    print(f"python {sys.version.split()[0]}; runes {len(c)}", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        table = list(pool.map(power, [(n, plain, c, 394 + n) for n in NS]))
        for n, mean, sd, zs in table:
            print(
                f"n {n}: null {mean:.3f} sd {sd:.3f}; plants z {min(zs):.1f} to {max(zs):.1f}; "
                f"reach {LINE}: {sum(z >= LINE for z in zs)} of {PLANTS}",
                flush=True,
            )
        if os.environ.get("CONTROLS_ONLY"):
            return
        for n, z, at in pool.map(scan, [(n, c, mean, sd) for n, mean, sd, _ in table]):
            print(f"   n {n}: real max z {z:.2f} at alignment {at}", flush=True)


if __name__ == "__main__":
    main()
