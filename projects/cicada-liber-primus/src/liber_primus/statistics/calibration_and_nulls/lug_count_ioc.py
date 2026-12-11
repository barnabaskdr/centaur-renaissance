"""Round #287: the ciphertext IoC an M-209-style lug-count key predicts over English under the skip rule, for 200
random settings of two wheel sets, against the unsolved text's IoC, with a uniform-key control band.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.calibration_and_nulls.lug_count_ioc
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

REPS, BARS = 200, 27
WHEELS = {"primes 17-37": (17, 19, 23, 29, 31, 37), "M-209": (26, 25, 23, 21, 19, 17)}


def ioc(x: np.ndarray) -> float:
    """Return the IoC of the runes, scaled by the alphabet size."""
    n = np.bincount(x, minlength=lp.N)
    return float((n * (n - 1)).sum() / (len(x) * (len(x) - 1)) * lp.N)


def lugkey(wheels: tuple[int, ...], *, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a lug-count key from random wheel pins and lug bars."""
    act = np.stack([rng.random(w)[np.arange(n) % w] < 0.5 for w in wheels] + [np.zeros(n, dtype=bool)])
    lugs = rng.integers(0, len(wheels) + 1, size=(BARS, 2))
    return (act[lugs[:, 0]] | act[lugs[:, 1]]).sum(axis=0) % lp.N


def main() -> None:
    """Build the uniform-key band, then simulate each wheel set and compare with the measured IoC."""
    rng = np.random.default_rng(287)
    real = np.concatenate([np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED])
    plain = [r for ws in lp.plain_segments() for w in ws for r in w]
    plain = (plain * (len(real) // len(plain) + 1))[: len(real)]
    n, measured = int(len(real) * 1.1), ioc(real)
    uni = [ioc(np.array(k1.encipher(plain=plain, k=rng.integers(0, lp.N, n), off=0))) for _ in range(REPS)]
    lo, hi = np.quantile(uni, [0.01, 0.99])
    print(f"python {sys.version.split()[0]}; unsolved runes {len(real)}; measured IoC {measured:.4f}", flush=True)
    print(f"   control (uniform key): band {lo:.4f}-{hi:.4f}; contains measured {lo <= measured <= hi}")
    for name, wheels in WHEELS.items():
        sims = [ioc(np.array(k1.encipher(plain=plain, k=lugkey(wheels, n=n, rng=rng), off=0))) for _ in range(REPS)]
        q1, q50 = np.quantile(sims, [0.01, 0.5])
        print(f"#287 {name}: simulated IoC 1st percentile {q1:.4f}, median {q50:.4f}; killed {q1 > measured}")


if __name__ == "__main__":
    main()
