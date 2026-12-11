"""Round #234: if a tenth of the plaintext is written in clear and the doublet check skips clear runes, the unsolved
doublets' values follow English (A, Spearman against the solved frequencies) and lag 2 is deficient (B, against
difference-permuted copies); ten simulated texts of that construction gate both.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.calibration_and_nulls.clear_rune_doublets
"""

import sys

import numpy as np
from scipy.stats import spearmanr

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

DRAWS, COPIES, LEVEL, PLANTS, GATE, CLEAR = 10_000, 1_000, 0.005, 10, 8, 0.095
PLAIN = np.array([r for ws in lp.plain_segments() for w in ws for r in w], dtype=np.int64)
ENGLISH = np.bincount(PLAIN, minlength=lp.N) / len(PLAIN)


def doublets(segs: list[np.ndarray]) -> np.ndarray:
    """Return the values of all doublet runes across the segments."""
    return np.concatenate([s[1:][s[1:] == s[:-1]] for s in segs])


def lag2(s: np.ndarray) -> int:
    """Return the count of runes equal to the one two places before."""
    return int((s[2:] == s[:-2]).sum())


def test_a(segs: list[np.ndarray], *, rng: np.random.Generator) -> tuple[float, float, int]:
    """Return the doublets' Spearman correlation with English, its null p and their count."""
    d = doublets(segs=segs)
    flat = np.concatenate(segs)
    freq = np.bincount(flat, minlength=lp.N) / len(flat)
    real = float(spearmanr(np.bincount(d, minlength=lp.N), ENGLISH)[0])
    null = np.array(
        [float(spearmanr(rng.multinomial(len(d), freq), ENGLISH)[0]) for _ in range(DRAWS)],
    )
    return real, float((np.nan_to_num(null, nan=-1.0) >= real).mean()), len(d)


def test_b(segs: list[np.ndarray], *, rng: np.random.Generator) -> tuple[float, float]:
    """Return the lag-2 z-score and the share of permuted copies at or below the real count."""
    real = sum(lag2(s=s) for s in segs)
    flat = np.concatenate(segs)
    p0 = float(((np.bincount(flat, minlength=lp.N) / len(flat)) ** 2).sum())
    pairs = sum(len(s) - 2 for s in segs)
    z = (real - pairs * p0) / np.sqrt(pairs * p0 * (1 - p0))
    null = np.array([sum(lag2(s=np.array(dshuffle(s, rng=rng))) for s in segs) for _ in range(COPIES)])
    return float(z), float((null <= real).mean())


def simulate(lengths: list[int], *, rng: np.random.Generator) -> list[np.ndarray]:
    """Return texts of the given lengths with a tenth in clear and doublets avoided elsewhere."""
    out = []
    for n in lengths:
        start = int(rng.integers(len(PLAIN)))
        p = np.resize(np.roll(PLAIN, -start), n)
        c, last = np.empty(n, dtype=np.int64), -1
        for i, pr in enumerate(p):
            if rng.random() < CLEAR:
                c[i] = pr
                continue
            x = (pr + rng.integers(lp.N)) % lp.N
            while x == last:
                x = (pr + rng.integers(lp.N)) % lp.N
            c[i] = last = x
        out.append(c)
    return out


def main() -> None:
    """Run the ten simulated plants, then tests A and B on the real segments."""
    rng = np.random.default_rng(234)
    segs = [np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i in lp.UNSOLVED]
    lengths = [len(s) for s in segs]
    runes = sum(lengths)
    print(f"python {sys.version.split()[0]}; segments {len(segs)}, runes {runes}; line p < {LEVEL}", flush=True)
    found = {"A": 0, "B": 0}
    for j in range(PLANTS):
        sim = simulate(lengths=lengths, rng=rng)
        ra, pa, nd = test_a(segs=sim, rng=rng)
        zb, pb = test_b(segs=sim, rng=rng)
        found["A"] += pa < LEVEL
        found["B"] += pb < LEVEL
        print(
            f"   plant {j}: doublets {nd} (rate {nd / runes:.4f}); A rho {ra:.3f} p {pa:.4f}; B z {zb:.2f} p {pb:.4f}",
            flush=True,
        )
    gates = {k: v >= GATE for k, v in found.items()}
    print(f"plants found: A {found['A']} of {PLANTS}, B {found['B']} of {PLANTS}; gates {gates}", flush=True)
    ra, pa, nd = test_a(segs=segs, rng=rng)
    zb, pb = test_b(segs=segs, rng=rng)
    print(f"real: doublets {nd} (rate {nd / runes:.4f})")
    print(f"A: rho {ra:.3f}, p {pa:.4f}; {'void' if not gates['A'] else f'departs {pa < LEVEL}'}")
    print(f"B: lag-2 z {zb:.2f}, p {pb:.4f}; {'void' if not gates['B'] else f'departs {pb < LEVEL}'}")


if __name__ == "__main__":
    main()
