"""Round #378: a class of plaintext runes exempt from the skip rule against the doublets, each doublet's second rune
then lying in the class, so the solved text's share of the class at each place predicts the unsolved doublet counts.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.exempt_rune_class
"""

import sys

import numpy as np
from scipy.stats import poisson

from liber_primus.core import gematria as lp
from liber_primus.statistics.prime_numerology.fixed_pair_sums import counts

PV = lp.primes(lp.N)
DRAWS = 5000
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23}
VOWELS = {"U", "O", "I", "EO", "E", "OE", "A", "AE", "Y", "IA", "EA"}
NAMES = list(lp.LATIN)
CLASSES = {
    "prime index": {r for r in range(lp.N) if r in PRIMES},
    "odd index": {r for r in range(lp.N) if r % 2},
    "even index": {r for r in range(lp.N) if r % 2 == 0},
    "vowels": {r for r in range(lp.N) if NAMES[r] in VOWELS},
    "consonants": {r for r in range(lp.N) if NAMES[r] not in VOWELS},
    "two-letter runes": {r for r in range(lp.N) if len(NAMES[r]) == 2},
    "one-letter runes": {r for r in range(lp.N) if len(NAMES[r]) == 1},
    "index multiple of 3": {r for r in range(lp.N) if r % 3 == 0},
    "index multiple of 5": {r for r in range(lp.N) if r % 5 == 0},
    "first half": set(range(14)),
    "last half": set(range(15, lp.N)),
    "F": {0},
    "prime value 1 mod 4": {r for r in range(lp.N) if int(PV[r]) % 4 == 1},
    "prime value 3 mod 4": {r for r in range(lp.N) if int(PV[r]) % 4 == 3},
}


def main() -> None:
    """Score each exempt rune class against the observed doublet counts and print the table."""
    inner, across, first, _ = counts(False)
    uin, uac, ufi, _ = counts(True)
    d = [sum(a == b for a, b in xs) for xs in (uin, uac, ufi)]
    print(f"python {sys.version.split()[0]}; classes {len(CLASSES)}; observed {d}", flush=True)
    rows = []
    for name, cls in CLASSES.items():
        share = [np.mean([b in cls for _, b in xs]) for xs in (inner, across, first)]
        sizes = (len(uin), len(uac), len(ufi))
        exp = [s * n / lp.N for s, n in zip(share, sizes, strict=True)]
        ok = [min(poisson.cdf(n, e), poisson.sf(n - 1, e)) >= 0.005 / 3 for n, e in zip(d, exp, strict=True)]
        rows.append(
            (sum(ok), -abs(exp[0] + exp[1] - d[0] - d[1]), name, round(share[0], 3), [round(e, 1) for e in exp])
        )
    rows.sort(reverse=True)
    print(f"#378 fitting all three counts: {sum(r[0] == 3 for r in rows)} of {len(rows)}", flush=True)
    for r in rows:
        print(f"   {r[0]} of 3: {r[2]}, inner share {r[3]}, expected inside, across, first {r[4]}", flush=True)
    rng = np.random.default_rng(378)
    sizes = (len(uin), len(uac), len(ufi))
    arrays = [np.array([b for _, b in xs]) for xs in (inner, across, first)]
    fit = 0
    for _ in range(DRAWS):
        cls = rng.choice(lp.N, 6, replace=False)
        exp = [np.isin(x, cls).mean() * n / lp.N for x, n in zip(arrays, sizes, strict=True)]
        fit += all(min(poisson.cdf(n, e), poisson.sf(n - 1, e)) >= 0.005 / 3 for n, e in zip(d, exp, strict=True))
    print(f"random 6-rune classes fitting all three: {fit} of {DRAWS}", flush=True)


if __name__ == "__main__":
    main()
