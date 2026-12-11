"""Round #314: unsolved word lengths fitted as solved lengths L plus Binomial(L, q) random nulls, q by maximum
likelihood with a word bootstrap, against eight prose texts fitted the same way and a half-split plant at q 0.10.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.binomial_null_lengths
"""

import sys

import numpy as np
from scipy.stats import binom, chi2

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods.unit_start_word_length import PROSE, latin_units, rune_units

CAP, REPS, IMPLIED = 15, 1000, 0.10
QS = np.round(np.arange(0, 0.4001, 0.005), 3)


def counts(lengths: list[int]) -> np.ndarray:
    """Return the capped word-length counts."""
    return np.bincount(np.minimum(lengths, CAP), minlength=CAP + 1)[1:]


def model(base: list[int]) -> np.ndarray:
    """Return the length laws of solved words plus Binomial nulls for each q."""
    pb = np.bincount(base) / len(base)
    out = np.zeros((len(QS), CAP))
    for qi, q in enumerate(QS):
        for n, w in enumerate(pb):
            if w:
                m = np.arange(n, n + n + 1)
                pm = w * binom.pmf(m - n, n, q)
                np.add.at(out[qi], np.minimum(m, CAP) - 1, pm)
    return np.clip(out, 1e-12, None)


def fit(c: np.ndarray, probs: np.ndarray) -> float:
    """Return the q of maximum likelihood."""
    return float(QS[np.argmax(np.log(probs) @ c)])


def gof(c: np.ndarray, *, p: np.ndarray) -> float:
    """Return the chi-square goodness-of-fit p-value."""
    e, o = list(p * c.sum()), list(c.astype(float))
    while len(e) > 2 and e[-1] < 5:
        e, o = [*e[:-2], e[-2] + e[-1]], [*o[:-2], o[-2] + o[-1]]
    stat = sum((a - b) ** 2 / b for a, b in zip(o, e, strict=True))
    return float(chi2.sf(stat, len(e) - 2))


def interval(lengths: np.ndarray, *, probs: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Return the 99 percent bootstrap interval of the fitted q."""
    boot = [fit(c=counts(lengths=rng.choice(lengths, len(lengths)).tolist()), probs=probs) for _ in range(REPS)]
    lo, hi = np.quantile(boot, [0.005, 0.995])
    return float(lo), float(hi)


def words(segs: list[int]) -> list[int]:
    """Return the word lengths of the given segments."""
    return [n for i in segs for u in rune_units(i=i) for n in u]


def main() -> None:
    """Fit q on the unsolved text, prose texts and the half-split plant."""
    rng = np.random.default_rng(314)
    half_a, half_b = words(segs=list(lp.SOLVED_PLAIN[0::2])), words(segs=list(lp.SOLVED_PLAIN[1::2]))
    planted = np.array([n + rng.binomial(n, IMPLIED) for n in half_b])
    pa = model(base=half_a)
    pq, (plo, phi) = fit(c=counts(lengths=planted.tolist()), probs=pa), interval(lengths=planted, probs=pa, rng=rng)
    gate = plo <= IMPLIED <= phi and plo > 0
    print(f"python {sys.version.split()[0]}; plant q {pq:.3f} (99% {plo:.3f}–{phi:.3f}); gate {gate}")
    base = words(segs=list(lp.SOLVED_PLAIN))
    probs = model(base=base)
    raw = k1.raw_texts()
    refs = {
        name: fit(c=counts(lengths=[n for u in latin_units(text=raw[name]) for n in u]), probs=probs) for name in PROSE
    }
    for name, q in refs.items():
        print(f"   reference {name}: q {q:.3f}")
    real = np.array(words(segs=list(lp.UNSOLVED)))
    c = counts(lengths=real.tolist())
    q = fit(c=c, probs=probs)
    lo, hi = interval(lengths=real, probs=probs, rng=rng)
    p = gof(c=c, p=probs[int(np.flatnonzero(q == QS)[0])])
    print(f"   unsolved words {len(real)}, base {len(base)}: q {q:.3f} (99% {lo:.3f}–{hi:.3f}); fit p {p:.4f}")
    print(f"   counts {c.tolist()}")
    excluded = not lo <= IMPLIED <= hi
    support = not excluded and q > max(refs.values()) and p >= 0.01
    print(f"#314 gate {gate}; excluded {gate and excluded}; support {gate and support}")


if __name__ == "__main__":
    main()
