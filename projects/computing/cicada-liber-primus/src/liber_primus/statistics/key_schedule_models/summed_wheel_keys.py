"""Round #452: a key of Z29 wheels summed, or any key periodic in its index, period to 1,500. Matches c_i = c_(i+l),
summed over a comb at a period's multiples, since each skip pulls the lag down by one. Difference operators on two
wheels leave four plaintext terms, whose IoC excess is far below the noise at 12,956 runes.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.summed_wheel_keys
"""

import os
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, tokens

N, MAX_LAG, MAX_PERIOD, COPIES, PLANTS, RATE, SKIPS = lp.N, 3100, 1500, 200, 10, 0.81, 361 / 12956
SETS = ((17, 19), (23, 29), (29, 31), (37, 41), (5, 7, 11), (7, 11, 13), (3, 5, 7, 11), (53, 59))


def matches(c: np.ndarray) -> np.ndarray:
    """Matches at lag 0..MAX_LAG, by FFT per rune value."""
    out, size = np.zeros(MAX_LAG + 1), 2 * len(c)
    for v in range(N):
        f = np.fft.rfft((c == v).astype(float), size)
        out += np.fft.irfft(f * f.conj(), size)[: MAX_LAG + 1]
    return np.round(out)


def top(c: np.ndarray) -> tuple[float, int]:
    """Largest comb z over periods, and its period; harmonic k sits near kP/(1 + SKIPS) with a Poisson spread."""
    f = np.bincount(c, minlength=N) / len(c)
    e = (len(c) - np.arange(MAX_LAG + 1)) * float(f @ f)
    cm, ce = np.r_[0, np.cumsum(matches(c))], np.r_[0, np.cumsum(e)]
    best = (-99.0, 0)
    for period in range(2, MAX_PERIOD + 1):
        over, var, last = 0.0, 0.0, 1
        for k in range(1, 3000 // period + 1):
            mid = k * period / (1 + SKIPS)
            w = 2 * np.sqrt(mid * SKIPS) + 1
            lo, hi = max(last + 1, int(mid - w)), int(mid + w) + 1
            if hi < lo:
                continue
            over += cm[hi + 1] - cm[lo] - (ce[hi + 1] - ce[lo])
            var += ce[hi + 1] - ce[lo]
            last = hi
        best = max(best, (over / np.sqrt(var), period))
    return float(best[0]), best[1]


def text(rng: np.random.Generator, n: int) -> list[int]:
    """Draw a random stretch of prose as plaintext runes."""
    book = PROSE[int(rng.integers(len(PROSE)))]
    w = tokens((lp.RAW / "gutenberg" / f"{book}.txt").read_text(encoding="utf-8"))[0]
    a = int(rng.integers(0, max(1, len(w) - n)))
    out: list[int] = []
    for x in w[a:]:
        out += runes(x)
        if len(out) >= n:
            return out[:n]
    return out


def wheels(lengths: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Return a key of summed Z29 wheels of the given lengths."""
    size = int(np.prod(lengths))
    return np.sum([rng.integers(0, N, n)[np.arange(size) % n] for n in lengths], axis=0) % N


def main() -> None:
    """Compare the comb statistic with difference-permuted nulls and wheel plants."""
    segs = lp.segments()
    c = np.array([r for i in lp.UNSOLVED for w in segs[i][0] for r in w], dtype=np.int64)
    rng = np.random.default_rng(452)
    nulls = sorted(top(np.array(dshuffle(c, rng=rng), dtype=np.int64))[0] for _ in range(COPIES))
    print(f"#452 runes {len(c)}, null maxima {nulls[0]:.2f} to {nulls[-1]:.2f}", flush=True)
    for s in SETS:
        got = []
        for _ in range(PLANTS):
            got.append(
                top(np.array(k1.encipher(text(rng, len(c)), k=wheels(s, rng), off=0, rate=RATE), dtype=np.int64))
            )
        vals = sorted(g[0] for g in got)
        above = sum(v > nulls[-1] for v in vals)
        print(f"   - plant {s}: z {vals[0]:.2f} to {vals[-1]:.2f}, {above} of {PLANTS} above the line", flush=True)
    if not os.environ.get("CONTROLS_ONLY"):
        z, period = top(c)
        print(f"#452 real z {z:.2f} at period {period}, against null max {nulls[-1]:.2f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
