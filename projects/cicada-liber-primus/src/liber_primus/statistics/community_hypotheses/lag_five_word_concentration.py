"""Round #247: whether the long-word lag-5 matches concentrate in a few words, by the overdispersion of per-word match
counts against binomials at the pooled rate, with five planted 5-rune-unit tokens as the control.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.lag_five_word_concentration
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp

MIN, LAG, DRAWS, PLANTS = 10, 5, 10_000, 5


def counts(ws: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Return per-word lag-5 pair counts and match counts."""
    n = np.array([len(w) - LAG for w in ws])
    m = np.array([sum(w[j] == w[j + LAG] for j in range(len(w) - LAG)) for w in ws])
    return n, m


def chi(n: np.ndarray, m: np.ndarray, rate: float) -> np.ndarray:
    """Return the overdispersion chi-square of match counts m against binomials at the given rate."""
    e = n * rate
    return ((m - e) ** 2 / (e * (1 - rate))).sum(axis=-1)


def test(ws: list[list[int]], rng: np.random.Generator) -> tuple[float, float, float]:
    """Return the real chi, its binomial-draw p value and the pooled rate for the words."""
    n, m = counts(ws=ws)
    rate = m.sum() / n.sum()
    real = float(chi(n=n, m=m, rate=rate))
    draws = rng.binomial(n=np.broadcast_to(n, (DRAWS, len(n))), p=rate)
    null = chi(n=n, m=draws, rate=rate)
    return real, float((null >= real).mean()), float(rate)


def main() -> None:
    """Test the long unsolved words for lag-5 concentration, with five planted tokens as the control."""
    rng = np.random.default_rng(247)
    ws = [w for i in lp.UNSOLVED for w in lp.segments()[i][0] if len(w) >= MIN]
    solved = [w for s in lp.plain_segments() for w in s if len(w) >= MIN]
    real, p, rate = test(ws=ws, rng=rng)
    print(f"python {sys.version.split()[0]}; long words {len(ws)}; lag-5 pairs {sum(len(w) - LAG for w in ws)}")
    print(
        f"length divisible by 5: unsolved {np.mean([len(w) % 5 == 0 for w in ws]):.3f} ({len(ws)} words), "
        f"solved {np.mean([len(w) % 5 == 0 for w in solved]):.3f} ({len(solved)} words)"
    )
    planted = [list(w) for w in ws]
    for j in rng.choice(len(ws), size=PLANTS, replace=False):
        unit = [int(x) for x in rng.integers(0, lp.N, size=LAG)]
        planted[j] = (unit * (len(ws[j]) // LAG + 1))[: len(ws[j])]
    _, pc, _ = test(ws=planted, rng=rng)
    print(f"control: p {pc:.4f}; passes {pc < 0.01}")
    print(
        f"real: match rate {rate:.4f}; chi-square {real:.1f} over {len(ws)} words; p {p:.4f}; concentrated {p < 0.01}"
    )
    n, m = counts(ws=ws)
    for j in np.argsort(-m)[:5]:
        print(f"   {int(m[j])} of {int(n[j])} pairs :: {lp.latin(ws[j])}")


if __name__ == "__main__":
    main()
