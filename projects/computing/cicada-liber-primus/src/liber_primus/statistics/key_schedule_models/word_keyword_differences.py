"""Round #224: within-word differences at positions 1-8, pooled and per segment, as the largest coincidence z against
difference-permuted copies; ten plants of a keyword restarted per word with a random per-word shift gate it.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.word_keyword_differences
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

POSITIONS, COPIES, LEVEL, PLANTS, GATE, SHORT = 8, 1000, 0.01, 10, 8, 200


def _z(d: np.ndarray) -> float:
    f = np.bincount(d, minlength=lp.N)
    pairs = len(d) * (len(d) - 1) / 2
    return float((f @ (f - 1) / 2 - pairs / lp.N) / np.sqrt(pairs / lp.N))


def zmax(groups: list[list[list[int]]]) -> float:
    """Return the largest z over positions, for the words of all groups pooled and of each group alone."""
    best = -99.0
    for words in [[w for g in groups for w in g], *groups]:
        for j in range(1, POSITIONS + 1):
            d = np.array([(w[j] - w[j - 1]) % lp.N for w in words if len(w) > j])
            if len(d) > 50:
                best = max(best, _z(d=d))
    return best


def resplit(c: list[int], *, lengths: list[int]) -> list[list[int]]:
    """Cut a rune list into words of the given lengths."""
    out, at = [], 0
    for n in lengths:
        out.append(c[at : at + n])
        at += n
    return out


def pvalue(groups: list[list[list[int]]], rng: np.random.Generator) -> tuple[float, float]:
    """Return the real largest z and its p against difference-permuted copies."""
    real = zmax(groups=groups)
    lengths = [[len(w) for w in g] for g in groups]
    null = []
    for _ in range(COPIES):
        null.append(
            zmax(
                [
                    resplit(dshuffle(np.array([r for w in g for r in w]), rng=rng), lengths=ln)
                    for g, ln in zip(groups, lengths, strict=True)
                ]
            )
        )
    return real, float((np.array(null) >= real).mean())


def main() -> None:
    """Test the unsolved segments and gate with ten per-word keyword plants."""
    rng = np.random.default_rng(224)
    segs = [lp.segments()[i][0] for i in lp.UNSOLVED if sum(map(len, lp.segments()[i][0])) >= SHORT]
    plain = [w for ws in lp.plain_segments() for w in ws if w]
    print(
        f"python {sys.version.split()[0]}; segments {len(segs)}; words {sum(map(len, segs))}; plain words {len(plain)}"
    )
    found = 0
    for j in range(PLANTS):
        key = rng.integers(lp.N, size=int(rng.integers(3, 9)))
        words = [
            [(r + int(key[i % len(key)]) + s) % lp.N for i, r in enumerate(w)]
            for w, s in zip(plain, rng.integers(lp.N, size=len(plain)), strict=True)
        ]
        z, pv = pvalue(groups=[words], rng=rng)
        found += pv < LEVEL
        print(f"   plant {j}: keyword length {len(key)}; max z {z:.2f}; p {pv:.4f}", flush=True)
    gate = found >= GATE
    print(f"plants found {found} of {PLANTS}; gate {gate}", flush=True)
    z, pv = pvalue(groups=[[list(w) for w in ws] for ws in segs], rng=rng)
    print(f"unsolved: max z {z:.2f}; p {pv:.4f}; {'void' if not gate else f'hit {pv < LEVEL}'}")


if __name__ == "__main__":
    main()
