"""Roadmap #026.3: whether #025.2's excess of within-word doublets at odd starts replicates in both halves of the
unsolved segments.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.pair_starts_in_halves
"""

import sys

from liber_primus.statistics.doublet_avoidance_rules import doublets_at_pair_starts as ad2

HALVES = ([7, 8, 9, 10, 11], [12, 13, 14, 15])
ALPHA = 0.05


def main() -> None:
    """Repeat the odd pair-start test in each half of the segments and print the results."""
    print(f"python {sys.version.split()[0]}; halves {HALVES}")
    signs, ps = [], []
    for half in HALVES:
        pairs, odd_pairs, doublets, odd_doublets = ad2.counts(segments=half, frame="word")
        line, p = ad2.test(segments=half, frame="word")
        signs.append(odd_doublets / doublets > odd_pairs / pairs)
        ps.append(p)
        print(f"AE3 segments {half}: {line}")
    print(f"   replicates {all(signs) and all(p < ALPHA for p in ps)}")


if __name__ == "__main__":
    main()
