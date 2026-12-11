"""Round #349: unsolved words exactly m runes long (m 5–10), which a check rune every m runes never leaves, against the
count the solved length share predicts, with the unsolved lengths passed through the law at m 6 as the plant.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.missing_length_counts
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.word_insertion_nulls.binomial_null_lengths import words

MS, PLANT_M, SHARE = range(5, 11), 6, 0.05


def tally(lengths: list[int], ref: list[int], m: int) -> tuple[int, float]:
    """Return the m-rune word count and the count the reference share predicts."""
    return sum(n == m for n in lengths), float(np.mean(np.array(ref) == m) * len(lengths))


def main() -> None:
    """Compare the unsolved m-rune counts with the solved prediction and the plant gate."""
    base, real = words(segs=list(lp.SOLVED_PLAIN)), words(segs=list(lp.UNSOLVED))
    pn, pe = tally(lengths=[n + n // PLANT_M for n in real], ref=base, m=PLANT_M)
    gate = pn <= SHARE * pe
    print(
        f"python {sys.version.split()[0]}; words {len(real)}, base {len(base)}; plant n {pn}, e {pe:.1f}; gate {gate}"
    )
    supported = []
    for m in MS:
        n, e = tally(lengths=real, ref=base, m=m)
        if n <= SHARE * e:
            supported.append(m)
        print(f"   m {m}: n {n}, e {e:.1f}, ratio {n / e:.3f}")
    print(f"#349 gate {gate}; supported {supported if gate else None}; excluded all {gate and not supported}")


if __name__ == "__main__":
    main()
