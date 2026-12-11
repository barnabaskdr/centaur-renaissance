"""Round #463: chain steps drawn from a table of primes, c_i = c_(i−1) ± q_i, so the zero step has rate 1/table size.
The step histogram must then fit the table's residues mod 29. Tables of the first N primes chosen evenly, or the
(P(p) + k)-th prime for flat k, whose shape comes from the solved rune shares. No key is assumed.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.prime_step_chain
"""

import os
import sys

import numpy as np
from scipy import stats

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN

N, SIZES, ALPHA, PLANTS = lp.N, range(120, 201), 1e-3, 10
FIRST = np.array(lp.primes(400), dtype=np.int64)
VALUES = np.array(lp.primes(N), dtype=np.int64)
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))


def even(n: int) -> np.ndarray:
    """Return the residue-mod-N histogram share of the first n primes."""
    return np.bincount(FIRST[:n] % N, minlength=N) / n


def indexed() -> np.ndarray:
    """Return the step shape of the (P(p) + k)-th prime table weighted by the solved rune shares."""
    out = np.zeros(N)
    for r in range(N):
        for k in range(N):
            out[FIRST[VALUES[r] + k - 1] % N] += SOLVED[r] / N
    return out


def fit(h: np.ndarray, shape: np.ndarray) -> tuple[float, float]:
    """Goodness of fit to a shape; a bin the shape forbids but the text holds is an outright miss."""
    e = shape * h.sum()
    if h[e == 0].sum() > 0:
        return float("inf"), 0.0
    keep = e > 0
    x = float(((h[keep] - e[keep]) ** 2 / e[keep]).sum())
    return x, float(stats.chi2.sf(x, int(keep.sum()) - 1))


def plant(shape: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw a multinomial step histogram of n steps from the given shape."""
    return rng.multinomial(n, shape).astype(float)


def main() -> None:
    """Run planted controls, then fit each prime-step table to the real cipher steps."""
    segs = lp.segments()
    rng = np.random.default_rng(463)
    parts = [np.array([r for w in segs[i][0] for r in w], dtype=np.int64) for i in lp.UNSOLVED]
    n = sum(len(p) - 1 for p in parts)
    forms = {f"first {s} primes": even(s) for s in SIZES} | {"(P(p) + k)-th prime": indexed()}
    print(f"steps {n}; zero rate of the indexed form {indexed()[0]:.4f}", flush=True)
    for name in ("first 168 primes", "(P(p) + k)-th prime"):
        own = [fit(plant(forms[name], n, rng), forms[name])[1] for _ in range(PLANTS)]
        flat = [fit(plant(np.r_[0.0066, np.full(28, 0.9934 / 28)], n, rng), forms[name])[1] for _ in range(PLANTS)]
        print(f"controls {name}: own p min {min(own):.4f}, flat steps p max {max(flat):.2e}", flush=True)
    worst = sum(fit(plant(s, n, rng), s)[1] >= ALPHA for s in forms.values() for _ in range(PLANTS))
    print(f"controls: {worst} of {PLANTS * len(forms)} plants fit their own form", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    h = np.zeros(N)
    for p in parts:
        h += np.bincount((p[1:] - p[:-1]) % N, minlength=N)
    rows = []
    for name, shape in forms.items():
        for sign in (1, -1):
            s = shape if sign == 1 else np.roll(shape[::-1], 1)
            rows.append((fit(h, s), name, sign))
    rows.sort(key=lambda r: -r[0][1])
    print(f"#463 forms {len(rows)}, standing at p >= {ALPHA}: {sum(r[0][1] >= ALPHA for r in rows)}", flush=True)
    for (x, p), name, sign in rows[:4]:
        print(f"   {name}, sign {sign:+d}: chi-square {x:.1f}, p {p:.2e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
