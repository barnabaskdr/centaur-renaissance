"""Roadmap #025.2: whether the unsolved pages' surviving doublets start at odd positions of a pairing frame, as a
Playfair-like tool suppressing repeats only inside a pair would leave them, in segment and word frames.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.doublets_at_pair_starts
"""

import itertools
import sys

from scipy.stats import binomtest

from liber_primus.core import gematria as lp

ALPHA = 0.005


def counts(segments: list[int], frame: str) -> tuple[int, int, int, int]:
    """Return (adjacent pairs, pairs at odd starts, doublets, doublets at odd starts) over the given segments."""
    segs = lp.segments()
    pairs = odd_pairs = doublets = odd_doublets = 0
    for i in segments:
        flat = [(r, w, n) for w, word in enumerate(segs[i][0]) for n, r in enumerate(word)]
        for pos, ((a, wa, na), (b, wb, _)) in enumerate(itertools.pairwise(flat)):
            if frame == "word" and wa != wb:
                continue
            odd = (na if frame == "word" else pos) % 2 == 1
            pairs += 1
            odd_pairs += odd
            doublets += a == b
            odd_doublets += odd and a == b
    return pairs, odd_pairs, doublets, odd_doublets


def test(segments: list[int], frame: str) -> tuple[str, float]:
    """Return a printable count line and the two-sided binomial p of odd-start doublets against all pairs."""
    pairs, odd_pairs, doublets, odd_doublets = counts(segments=segments, frame=frame)
    share = odd_pairs / pairs
    p = binomtest(odd_doublets, doublets, share).pvalue
    line = (
        f"doublets {doublets}, at odd starts {odd_doublets} ({odd_doublets / doublets:.3f}); "
        f"all pairs at odd starts {share:.3f}; binomial p {p:.3g}"
    )
    return line, p


def main() -> None:
    """Test pair-start parity of the unsolved doublets in segment and word frames and print them."""
    print(f"python {sys.version.split()[0]}; unsolved segments {lp.UNSOLVED}")
    for frame in ("segment", "word"):
        line, p = test(segments=lp.UNSOLVED, frame=frame)
        print(f"AD2 {frame} frame: {line}; pairing {p < ALPHA}")


if __name__ == "__main__":
    main()
