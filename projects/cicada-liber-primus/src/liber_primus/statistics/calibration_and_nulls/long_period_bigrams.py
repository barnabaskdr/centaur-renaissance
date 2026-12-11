"""Round #512: repeated bigrams of runes P apart, above period 60 on the whole stream and by segment, after Z340's
peak. Null: permutations inside each segment. z per P, and a family-wise line on the shuffles' largest |z|.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.calibration_and_nulls.long_period_bigrams
"""

import sys

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import first_departure_battery as s1

N, SHUFFLES, PLANTS, STEP = lp.N, 400, 10, 211
WHOLE = list(range(61, 2001))


def repeats(c: np.ndarray, *, ps: list[int]) -> np.ndarray:
    """Pairs of equal bigrams: tokens minus distinct is fixed once all 841 bigrams occur."""
    out = []
    for p in ps:
        t = np.bincount(c[:-p] * N + c[p:], minlength=N * N)
        out.append((t * (t - 1) // 2).sum())
    return np.array(out, dtype=float)


def scan(c: np.ndarray, ps: list[int], rng: np.random.Generator) -> tuple[float, int, float]:
    """Largest |z| and its period, against the 99.5th percentile of the shuffles' largest |z|."""
    t = np.array([repeats(rng.permutation(c), ps=ps) for _ in range(SHUFFLES)])
    mu, sd = t.mean(axis=0), t.std(axis=0)
    z = (repeats(c, ps=ps) - mu) / sd
    line = float(np.quantile(np.abs((t - mu) / sd).max(axis=1), 0.995))
    j = int(np.abs(z).argmax())
    return float(z[j]), ps[j], line


def plant(flat: np.ndarray, noise: float, rng: np.random.Generator, n: int) -> np.ndarray:
    """Return English plaintext under a random substitution with noise, dealt at a fixed step."""
    s = int(rng.integers(0, len(flat) - n))
    text = rng.permutation(N)[flat[s : s + n]]
    swap = rng.random(n) < noise
    text = np.where(swap, rng.integers(0, N, size=n), text)
    out = np.empty(n, dtype=np.int64)
    out[(np.arange(n) * STEP) % n] = text
    return out


def main() -> None:
    """Check plants at two noise levels against the line, then scan the real stream and segments."""
    rng = np.random.default_rng(512)
    c, lay = s1.unsolved()
    flat = np.array([r for w in english() for r in w])
    for noise in (0.0, 0.4):
        first = plant(flat, noise, rng, len(c))
        top, at, line = scan(first, WHOLE, rng)
        hits = 0
        for _ in range(PLANTS):
            q = plant(flat, noise, rng, len(c))
            t = np.array([repeats(rng.permutation(q), ps=[STEP])[0] for _ in range(40)])
            hits += abs(repeats(q, ps=[STEP])[0] - t.mean()) / t.std() >= line
        print(
            f"plants noise {noise}: {hits} of {PLANTS} over {line:.2f}; first plant top z {top:.2f} at {at}", flush=True
        )
    z, p, line = scan(c, WHOLE, rng)
    print(f"whole stream, P 61 to 2000: top z {z:.2f} at P {p}, line {line:.2f}, over {abs(z) >= line}", flush=True)
    worst = []
    for s in np.unique(lay.seg):
        q = c[lay.seg == s]
        if len(q) < 50:
            continue
        ps = list(range(2, min(200, len(q) // 4) + 1))
        z, p, line = scan(q, ps, rng)
        worst.append(abs(z) >= line)
        print(
            f"segment {s}, n {len(q)}, P 2 to {ps[-1]}: top z {z:.2f} at P {p}, line {line:.2f}, over {worst[-1]}",
            flush=True,
        )
    print(f"segments over their line: {sum(worst)} of {len(worst)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
