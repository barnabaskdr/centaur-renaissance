"""Round #237: the unsolved word lengths scored by multinomial log-likelihood under the solved plaintext and under the
integers 1-9,999 and the first 1,229 primes written out as British English number words, each transliterated.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.number_word_likelihood
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp

ONES = "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN SIXTEEN SEVENTEEN"
ONES = [*ONES.split(), "EIGHTEEN", "NINETEEN"]
TENS = ["_", "_", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY"]
BINS, MARGIN = 12, float(np.log(100))


def words(n: int) -> list[str]:
    """Return n below 10,000 as British English number words."""
    out = []
    if n >= 1000:
        out += [ONES[n // 1000], "THOUSAND"]
        n %= 1000
        if 0 < n < 100:
            out.append("AND")
    if n >= 100:
        out += [ONES[n // 100], "HUNDRED"]
        n %= 100
        if n:
            out.append("AND")
    if n >= 20:
        out.append(TENS[n // 10])
        n %= 10
    if n:
        out.append(ONES[n])
    return out


def hist(lengths: list[int]) -> np.ndarray:
    """Return the word-length histogram capped at the last bin."""
    return np.bincount(np.minimum(lengths, BINS), minlength=BINS + 1)[1:]


def lengths(ws: list[str]) -> list[int]:
    """Return the rune counts of transliterated words."""
    return [len(runes(w)) for w in ws]


def main() -> None:
    """Score the unsolved lengths under the solved text, the integers and the primes."""
    unsolved = hist(lengths=[len(w) for i in lp.UNSOLVED for w in lp.segments()[i][0]])
    refs = {
        "solved plaintext": hist(lengths=[len(w) for ws in lp.plain_segments() for w in ws]),
        "integers 1-9,999": hist(lengths=lengths(ws=[w for n in range(1, 10_000) for w in words(n=n)])),
        "first 1,229 primes": hist(lengths=lengths(ws=[w for n in lp.primes(1229) for w in words(n=n)])),
    }
    print(f"python {sys.version.split()[0]}; unsolved words {unsolved.sum()}; bins 1-{BINS - 1} and {BINS}+")
    print(f"   unsolved: share of 1-2 rune words {unsolved[:2].sum() / unsolved.sum():.3f}; counts {unsolved.tolist()}")
    ll = {}
    for name, h in refs.items():
        p = (h + 0.5) / (h + 0.5).sum()
        ll[name] = float((unsolved * np.log(p)).sum())
        print(f"   {name}: share 1-2 {h[:2].sum() / h.sum():.3f}; log-likelihood {ll[name]:.1f}; counts {h.tolist()}")
    solved, nums = ll["solved plaintext"], [ll["integers 1-9,999"], ll["first 1,229 primes"]]
    verdict = (
        "excluded"
        if all(solved - x > MARGIN for x in nums)
        else "supported"
        if any(x - solved > MARGIN for x in nums)
        else "undecided"
    )
    print(f"margins over the solved plaintext: {[round(x - solved, 1) for x in nums]}; number-word plaintext {verdict}")


if __name__ == "__main__":
    main()
