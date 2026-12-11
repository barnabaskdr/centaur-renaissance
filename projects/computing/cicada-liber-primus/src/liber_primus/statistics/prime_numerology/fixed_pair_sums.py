"""Round #372: the solved text's rate of adjacent pairs with a fixed sum, for each sum t, inside words and across word
breaks, against the unsolved doublet counts a chain c_i = c_(i-1) + k(p_i + p_(i-1) - t) would have to give.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.fixed_pair_sums
"""

import itertools
import sys

import numpy as np
from scipy.stats import poisson

from liber_primus.core import gematria as lp

PV = lp.primes(lp.N)


def counts(
    unsolved: bool,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]], list[list[int]]]:
    """Return pairs inside words, pairs across word breaks, each word's first pair, and the words."""
    words = (
        [w for i in lp.UNSOLVED for w in lp.segments()[i][0]]
        if unsolved
        else [w for s in lp.plain_segments() for w in s]
    )
    inner = [(a, b) for w in words for a, b in itertools.pairwise(w)]
    first = [(w[0], w[1]) for w in words if len(w) > 1]
    across = [(u[-1], v[0]) for u, v in itertools.pairwise(words) if u and v]
    return inner, across, first, words


def main() -> None:
    """Compare solved fixed-sum pair rates with the unsolved doublet counts a chain would give."""
    inner, across, first, _words = counts(False)
    uin, uac, ufi, _uw = counts(True)
    d = [sum(a == b for a, b in xs) for xs in (uin, uac, ufi)]
    print(
        f"python {sys.version.split()[0]}; solved pairs {len(inner)} {len(across)} {len(first)}; unsolved {len(uin)} {len(uac)} {len(ufi)}",
        flush=True,
    )
    print(
        f"unsolved doublets inside {d[0]}, across {d[1]}, first pair {d[2]}; rates {d[0] / len(uin):.4f} {d[1] / len(uac):.4f}",
        flush=True,
    )
    rows = []
    forms = {
        "index sum mod 29": (lambda a, b: (a + b) % lp.N, lp.N),
        "prime sum mod 29": (lambda a, b: (int(PV[a]) + int(PV[b])) % lp.N, lp.N),
    }
    for name, (f, top) in forms.items():
        for t in range(top):
            r = [np.mean([f(a, b) == t for a, b in xs]) for xs in (inner, across, first)]
            exp = [r[0] * len(uin), r[1] * len(uac), r[2] * len(ufi)]
            if exp[0] <= 0 or exp[1] <= 0:
                continue
            ok = [min(poisson.cdf(n, e), poisson.sf(n - 1, e)) >= 0.005 / 3 for n, e in zip(d, exp, strict=True)]
            rows.append((sum(ok), -abs(exp[0] - d[0]), name, t, [round(e, 1) for e in exp]))
    rows.sort(reverse=True)
    print(f"#372 sums tried {len(rows)}; fitting all three counts {sum(r[0] == 3 for r in rows)}", flush=True)
    for r in rows[:10]:
        print(f"   {r[0]} of 3 fit: {r[2]} t={r[3]} expected inside, across, first {r[4]}", flush=True)


if __name__ == "__main__":
    main()
