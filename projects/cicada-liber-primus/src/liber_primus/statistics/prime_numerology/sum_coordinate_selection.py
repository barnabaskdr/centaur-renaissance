"""Round #311: unsolved runes selected at the solved words' Gematria sums or running sums (mod the stream, mod each
segment, or as gaps), scored by IoC against random selections and trigram order against reorderings, with a plant.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.sum_coordinate_selection
"""

import itertools
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2

REPS, LINE = 10_000, 3.5
PV = lp.primes(lp.N)
SUMS = [sum(PV[r] for r in w) for ws in lp.plain_segments() for w in ws]
RUNNING = list(itertools.accumulate(SUMS))


def positions(xs: list[int], *, mode: str, lens: list[int], total: int) -> np.ndarray:
    """Return the stream positions selected by the sums under the given mode."""
    if mode == "mod stream":
        return np.array(xs) % total
    if mode == "mod segment":
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        return np.array([starts[j % len(lens)] + x % lens[j % len(lens)] for j, x in enumerate(xs)])
    return np.cumsum(xs) % total


def zs(sel: np.ndarray, stream: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Return the IoC z and the trigram z of a selection against random selections and reorderings."""
    ioc = lp.ioc(sel)
    null = [lp.ioc(stream[rng.integers(0, len(stream), len(sel))]) for _ in range(REPS)]
    tri = float(d2.MODEL.score_batch(sel[None, :])[0])
    perm = d2.MODEL.score_batch(np.array([rng.permutation(sel) for _ in range(REPS)]))
    return (ioc - np.mean(null)) / np.std(null), (tri - perm.mean()) / perm.std()


def main() -> None:
    """Score each selection mode against random selections and reorderings with a plant."""
    rng = np.random.default_rng(311)
    segs = [[r for w in lp.segments()[i][0] for r in w] for i in lp.UNSOLVED]
    lens = [len(s) for s in segs]
    stream = np.array([r for s in segs for r in s])
    plant = rng.permutation(stream)
    pp = positions(xs=RUNNING, mode="mod stream", lens=lens, total=len(stream))
    plant[pp] = [r for w in lp.plain_segments()[3] for r in w][: len(pp)]
    pz = zs(sel=plant[pp], stream=plant, rng=rng)
    ok = min(pz) >= LINE
    print(f"python {sys.version.split()[0]}; words {len(SUMS)}; plant z IoC {pz[0]:.2f}, order {pz[1]:.2f}; gate {ok}")
    hit = False
    for (name, xs), mode in itertools.product(
        (("sums", SUMS), ("running sums", RUNNING)), ("mod stream", "mod segment", "gaps")
    ):
        sel = stream[positions(xs=xs, mode=mode, lens=lens, total=len(stream))]
        zi, zo = zs(sel=sel, stream=stream, rng=rng)
        hit |= max(zi, zo) >= LINE
        print(f"   {name}, {mode}: IoC {lp.ioc(sel):.3f} z {zi:.2f}; order z {zo:.2f} :: {lp.latin(sel[:24].tolist())}")
    print(f"#311 hit {hit and ok}; any real z at the line {hit}")


if __name__ == "__main__":
    main()
