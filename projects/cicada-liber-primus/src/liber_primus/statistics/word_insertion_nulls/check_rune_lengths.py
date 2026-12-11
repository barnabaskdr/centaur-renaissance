"""Round #348: unsolved word lengths fitted as solved lengths L + ⌊L/m⌋ for m 5–10 (a check rune every m runes),
against the identity and #314's binomial-null law, with an odd-from-even half-split plant at m 6.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.check_rune_lengths
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.word_insertion_nulls.binomial_null_lengths import CAP, QS, counts, gof, model, words

MS, PLANT_M = range(5, 11), 6


def law(base: list[int], m: int | None) -> np.ndarray:
    """Return the length law of solved words with a check rune every m runes."""
    c = counts(lengths=[n + (n // m if m else 0) for n in base])
    return np.clip(c / c.sum(), 1e-12, None)


def fits(base: list[int], target: list[int]) -> tuple[np.ndarray, dict]:
    """Return the counts and the log-likelihood and fit p for each m."""
    c = counts(lengths=target)
    out = {m: (float(np.log(law(base=base, m=m)) @ c), gof(c=c, p=law(base=base, m=m))) for m in MS}
    return c, out


def main() -> None:
    """Fit each m on the unsolved lengths with the odd-from-even plant gate."""
    even, odd = words(segs=list(lp.SOLVED_PLAIN[0::2])), words(segs=list(lp.SOLVED_PLAIN[1::2]))
    _, pf = fits(base=even, target=[n + n // PLANT_M for n in odd])
    pm = max(pf, key=lambda m: pf[m][0])
    gate = pm == PLANT_M and pf[pm][1] >= 0.01
    print(f"python {sys.version.split()[0]}; plant best m {pm}, fit p {pf[pm][1]:.4f}; gate {gate}; cap {CAP}")
    base, real = words(segs=list(lp.SOLVED_PLAIN)), words(segs=list(lp.UNSOLVED))
    c, rf = fits(base=base, target=real)
    ident = float(np.log(law(base=base, m=None)) @ c)
    bl = np.log(model(base=base)) @ c
    binom, bq = float(bl.max()), float(QS[np.argmax(bl)])
    print(
        f"   words {len(real)}, base {len(base)}; identity loglik {ident:.1f}; binomial q {bq:.3f} loglik {binom:.1f}"
    )
    for m, (ll, p) in rf.items():
        print(f"   m {m}: loglik {ll:.1f}, fit p {p:.4f}")
    best = max(rf, key=lambda m: rf[m][0])
    ll, p = rf[best]
    support = ll > ident and ll > binom and p >= 0.01
    excluded = all(v[1] < 0.01 for v in rf.values()) or all(v[0] < binom for v in rf.values())
    print(f"#348 gate {gate}; best m {best}; support {gate and support}; excluded {gate and excluded}")


if __name__ == "__main__":
    main()
