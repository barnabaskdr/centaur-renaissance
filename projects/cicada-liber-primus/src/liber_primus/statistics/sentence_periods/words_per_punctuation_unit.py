"""Round #350: lag-1 autocorrelation of words per punctuation unit on the unsolved segments against unit-order
shuffles, the solved segments and eight prose texts, with a block-sorted solved litany as the plant.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.words_per_punctuation_unit
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods.unit_start_word_length import PROSE, latin_units, rune_units

REPS, BLOCK = 10_000, 10


def ac(xs: np.ndarray) -> float:
    """Return the lag-1 autocorrelation of a series."""
    return float(np.corrcoef(xs[:-1], xs[1:])[0, 1])


def test(xs: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Return the autocorrelation and its permutation p-value."""
    v = ac(xs=xs)
    null = np.array([ac(xs=rng.permutation(xs)) for _ in range(REPS)])
    return v, float((1 + np.sum(null >= v)) / (1 + REPS))


def main() -> None:
    """Test unsolved, solved and prose unit counts against shuffles with a plant."""
    rng = np.random.default_rng(350)
    solved = np.array([len(u) for i in lp.SOLVED_PLAIN for u in rune_units(i=i)])
    raw = k1.raw_texts()
    refs = {"solved Liber Primus": ac(xs=solved)}
    refs |= {name: ac(xs=np.array([len(u) for u in latin_units(text=raw[name])])) for name in PROSE}
    rmin, rmax = min(refs.values()), max(refs.values())
    plant = np.concatenate([np.sort(solved[j : j + BLOCK]) for j in range(0, len(solved), BLOCK)])
    pv, pp = test(xs=plant, rng=rng)
    gate = pp < 0.01 and pv > rmax
    print(f"python {sys.version.split()[0]}; plant ac {pv:.3f} p {pp:.4f}; gate {gate}")
    for name, v in refs.items():
        print(f"   reference {name}: ac {v:.3f}")
    real = np.array([len(u) for i in lp.UNSOLVED for u in rune_units(i=i)])
    v, p = test(xs=real, rng=rng)
    print(f"   unsolved units {len(real)}, mean words {real.mean():.2f}: ac {v:.3f}, shuffle p {p:.4f}")
    support, excluded = p < 0.01 and v > rmax, rmin <= v <= rmax
    print(f"#350 gate {gate}; support {gate and support}; excluded {gate and excluded}")


if __name__ == "__main__":
    main()
