"""Roadmap #024.3: detection floors f*(T) of statistics that no substitution changes (IoC, bigram IoC, doublet share,
repeated trigrams), on solved plaintext under a random sigma with a share f of positions kept and the rest uniform
runes.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.calibration_and_nulls.detection_floor_ladder
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.scoring_floors import detection_floor_gradient as ac1

N = lp.N
NULLS = 100_000
TRIALS = 200
LENGTHS = (200, 400)
CHUNK = 1000
PLAIN = np.array([r for ws in lp.plain_segments() for w in ws for r in w])


def stats(y: np.ndarray) -> np.ndarray:
    """Return (rows, 4) of IoC, bigram IoC, doublet share and the count of trigrams seen more than once."""
    out = []
    for a in range(0, len(y), CHUNK):
        b = y[a : a + CHUNK]
        m, _n = b.shape
        rows = np.arange(m)[:, None]
        cols = []
        for width, idx in ((N, b), (N**2, b[:, :-1] * N + b[:, 1:])):
            c = np.bincount((rows * width + idx).ravel(), minlength=m * width).reshape(m, width)
            k = idx.shape[1]
            cols.append((c * (c - 1)).sum(axis=1) / (k * (k - 1)) * width)
        cols.append((b[:, 1:] == b[:, :-1]).mean(axis=1))
        tri = b[:, :-2] * N**2 + b[:, 1:-1] * N + b[:, 2:]
        c = np.bincount((rows * N**3 + tri).ravel(), minlength=m * N**3).reshape(m, N**3)
        cols.append((c > 1).sum(axis=1))
        out.append(np.stack(cols, axis=1))
    return np.vstack(out)


def planted(n: int, f: float, pattern: str, rng: np.random.Generator) -> np.ndarray:
    """Return solved plaintext under a random substitution with scattered or block errors."""
    starts = rng.integers(0, len(PLAIN) - n, TRIALS)
    y = np.stack([rng.permutation(N)[PLAIN[s : s + n]] for s in starts])
    if pattern == "scattered":
        bad = rng.random((TRIALS, n)) >= f
    else:
        bad = np.repeat(rng.random((TRIALS, -(-n // ac1.BLOCK))) >= f, ac1.BLOCK, axis=1)[:, :n]
    return np.where(bad, rng.integers(0, N, (TRIALS, n)), y)


def main() -> None:
    """Print each statistic's null maximum and detection floor per head length and error pattern."""
    rng = np.random.default_rng(3301)
    names = ("IoC", "bigram IoC", "doublet share", "repeated trigrams")
    print(f"python {sys.version.split()[0]}; plaintext runes {len(PLAIN)}; nulls {NULLS}; {TRIALS} trials per f")
    for n in LENGTHS:
        null = stats(rng.integers(0, N, (NULLS, n)))
        full = stats(planted(n=n, f=1.0, pattern="scattered", rng=rng))
        sign = np.sign(full.mean(axis=0) - null.mean(axis=0))
        print(
            f"AC3 head {n}: plaintext means {np.round(full.mean(axis=0), 4)}, null means {np.round(null.mean(axis=0), 4)}"
        )
        for s, name in enumerate(names):
            ex = ac1.expected_max(null=sign[s] * null[:, s], sizes=ac1.SIZES)
            for pattern in ("scattered", "blocks"):
                curve = {
                    float(f): sign[s] * stats(planted(n=n, f=float(f), pattern=pattern, rng=rng))[:, s]
                    for f in ac1.FRACTIONS
                }
                print(
                    f"   {name} ({'+' if sign[s] > 0 else '-'}), {pattern}: f*(T) "
                    + "; ".join(f"1e{int(np.log10(t))} {ac1.floor(curve, v)}" for t, (v, _) in ex.items())
                )


if __name__ == "__main__":
    main()
