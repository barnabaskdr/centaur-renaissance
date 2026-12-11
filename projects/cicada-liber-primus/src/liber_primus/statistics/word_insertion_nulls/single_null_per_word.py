"""Round #320: unsolved word lengths fitted as solved lengths plus one random null per word with probability r, by
#314's likelihood, bootstrap, fit test, prose references and half-split plant (planted at r 0.5).
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_insertion_nulls.single_null_per_word
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods.unit_start_word_length import PROSE, latin_units
from liber_primus.statistics.word_insertion_nulls.binomial_null_lengths import CAP, REPS, counts, gof, words

RS = np.round(np.arange(0, 1.0001, 0.005), 3)
PLANT = 0.5


def model(base: list[int]) -> np.ndarray:
    """Return the length laws of solved words with one null per word at each r."""
    pb = np.bincount(np.minimum(base, CAP), minlength=CAP + 2)[1 : CAP + 1] / len(base)
    out = np.array([(1 - r) * pb + r * np.r_[0, pb[:-1]] for r in RS])
    out[:, -1] += RS * pb[-1]
    return np.clip(out, 1e-12, None)


def fit(c: np.ndarray, probs: np.ndarray) -> float:
    """Return the r of maximum likelihood."""
    return float(RS[np.argmax(np.log(probs) @ c)])


def interval(lengths: np.ndarray, *, probs: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Return the 99 percent bootstrap interval of the fitted r."""
    boot = [fit(c=counts(lengths=rng.choice(lengths, len(lengths)).tolist()), probs=probs) for _ in range(REPS)]
    lo, hi = np.quantile(boot, [0.005, 0.995])
    return float(lo), float(hi)


def main() -> None:
    """Fit r on the unsolved text, prose references and the half-split plant."""
    rng = np.random.default_rng(320)
    half_a, half_b = words(segs=list(lp.SOLVED_PLAIN[0::2])), words(segs=list(lp.SOLVED_PLAIN[1::2]))
    planted = np.array([n + rng.binomial(1, PLANT) for n in half_b])
    pa = model(base=half_a)
    pr, (plo, phi) = fit(c=counts(lengths=planted.tolist()), probs=pa), interval(lengths=planted, probs=pa, rng=rng)
    gate = plo <= PLANT <= phi and plo > 0
    print(f"python {sys.version.split()[0]}; plant r {pr:.3f} (99% {plo:.3f}–{phi:.3f}); gate {gate}")
    base = words(segs=list(lp.SOLVED_PLAIN))
    probs = model(base=base)
    raw = k1.raw_texts()
    refs = {
        name: fit(c=counts(lengths=[n for u in latin_units(text=raw[name]) for n in u]), probs=probs) for name in PROSE
    }
    for name, r in refs.items():
        print(f"   reference {name}: r {r:.3f}")
    real = np.array(words(segs=list(lp.UNSOLVED)))
    c = counts(lengths=real.tolist())
    r = fit(c=c, probs=probs)
    lo, hi = interval(lengths=real, probs=probs, rng=rng)
    p = gof(c=c, p=probs[int(np.flatnonzero(r == RS)[0])])
    print(f"   unsolved words {len(real)}: r {r:.3f} (99% {lo:.3f}–{hi:.3f}); fit p {p:.4f}")
    support = r > max(refs.values()) and p >= 0.01
    print(f"#320 gate {gate}; support {gate and support}; excluded {gate and p < 0.01}")


if __name__ == "__main__":
    main()
