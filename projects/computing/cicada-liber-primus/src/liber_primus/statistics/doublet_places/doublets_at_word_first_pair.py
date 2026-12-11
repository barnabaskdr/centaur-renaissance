"""Round #219: the unsolved segments' inside-word doublets at a word's first pair, against the solved text's share
under a Beta-binomial (a doublet-keeping cipher over lapsed spelling) and the within-word pair share (the skip
rule).
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.doublets_at_word_first_pair
"""

import sys

from scipy import stats

from liber_primus.core import gematria as lp

LEVEL = 0.01


def places(words: list[list[int]]) -> tuple[int, int, int, int]:
    """Return doublets at a word's first pair, other inside-word doublets, first pairs and all within-word pairs."""
    first = other = pairs0 = pairs = 0
    for w in words:
        for j in range(len(w) - 1):
            pairs += 1
            pairs0 += j == 0
            if w[j] == w[j + 1]:
                first += j == 0
                other += j != 0
    return first, other, pairs0, pairs


def main() -> None:
    """Compare first-pair doublets with the solved-text Beta-binomial and print the verdict."""
    a, b, _, _ = places(words=[w for ws in lp.plain_segments() for w in ws])
    k, rest, p0, p = places(words=[w for i in lp.UNSOLVED for w in lp.segments()[i][0]])
    n, u = k + rest, p0 / p
    print(f"python {sys.version.split()[0]}; solved inside-word doublets: {a} at a first pair, {b} elsewhere")
    print(f"unsolved: {n} inside-word doublets; first pairs {p0} of {p} within-word pairs, u {u:.4f}")
    bb = stats.betabinom(n=n, a=1 + a, b=1 + b)
    cut = next(x for x in range(n + 1) if bb.sf(x - 1) < LEVEL)
    power = stats.binom(n=n, p=u).sf(cut - 1)
    print(f"power: excluded at k >= {cut}; P(k >= {cut}) under u = {power:.3f}")
    p_keep, p_skip = float(bb.sf(k - 1)), float(stats.binom(n=n, p=u).cdf(k))
    print(
        f"observed k {k} of {n} ({k / max(n, 1):.3f}); P(K >= k | doublet-keeping) {p_keep:.4g}; P(K <= k | skip) {p_skip:.4g}"
    )
    verdict = "excluded" if p_keep < LEVEL else "kept" if p_skip < LEVEL else "no power: partly tested"
    print(f"doublet-keeping over lapsed spelling: {verdict}")
    print(f"solved share {a / (a + b):.3f}; expected k under it {n * (1 + a) / (2 + a + b):.1f}, under u {n * u:.1f}")


if __name__ == "__main__":
    main()
