"""Round #195: the column IoC ratio minus 1 at periods 1-30 on each unsolved segment and the whole stream, against
1,000 difference-permuted copies per segment; planted English under a periodic key with the skip rule is the
control.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.lag_and_period_scans.column_ioc_ratios
"""

import sys
import time

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp

COPIES, PERIODS, Z, PLANTS, GATE, SKIP = 1_000, range(1, 31), 4.13, 10, 9, 0.81


def columns(c: np.ndarray) -> np.ndarray:
    """Return the column IoC ratio minus 1 at each period for each row of a (m, n) rune array."""
    m, n = c.shape
    out = []
    for p in PERIODS:
        idx = (np.arange(m)[:, None] * p + np.arange(n) % p) * lp.N + c
        k = np.bincount(idx.ravel(), minlength=m * p * lp.N).reshape(m, p, lp.N)
        t = k.sum(axis=2)
        out.append(((k * (k - 1)).sum(axis=2) / (t * (t - 1))).mean(axis=1) * lp.N - 1)
    return np.stack(out, axis=1)


def copies(c: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return difference-permuted copies of a segment."""
    d = rng.permuted(np.tile((np.diff(c)) % lp.N, (COPIES, 1)), axis=1)
    return (c[0] + np.concatenate([np.zeros((COPIES, 1), dtype=int), np.cumsum(d, axis=1)], axis=1)) % lp.N


def plant(n: int, english: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Plant English under a random periodic key with the skip rule."""
    period = int(rng.integers(7, 31))
    key = rng.integers(lp.N, size=period)
    a = int(rng.integers(len(english) - 2 * n))
    out, j = [], 0
    for x in english[a:]:
        y = (x + key[j % period]) % lp.N
        if out and y == out[-1] and rng.random() < SKIP:
            j += 1
            y = (x + key[j % period]) % lp.N
        out.append(y)
        j += 1
        if len(out) == n:
            return np.array(out), period
    raise ValueError(n)


def zscores(real: np.ndarray, *, null: np.ndarray) -> np.ndarray:
    """Return the z of the real ratios against the nulls."""
    return (real - null.mean(axis=0)) / null.std(axis=0)


def main() -> None:
    """Score periods 1-30 on each segment and the whole stream against the copies."""
    rng = np.random.default_rng(195)
    t = time.time()
    segs = lp.segments()
    units = {f"segment {i}": np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED}
    units = {k: v for k, v in units.items() if len(v) >= 200}
    print(f"python {sys.version.split()[0]}; units {[(k, len(v)) for k, v in units.items()]}; periods 1-30")
    nulls = {k: copies(c=v, rng=rng) for k, v in units.items()}
    whole = np.concatenate(list(units.values()))
    zs = {k: zscores(real=columns(c=v[None, :])[0], null=columns(c=nulls[k])) for k, v in units.items()}
    real_whole = columns(c=whole[None, :])[0]
    zs["whole stream"] = zscores(real=real_whole, null=columns(c=np.concatenate(list(nulls.values()), axis=1)))
    p = int(np.argmax(np.abs(real_whole)))
    print(
        f"   whole stream: largest |ratio - 1| {abs(real_whole[p]):.4f} at period {p + 1}, z {zs['whole stream'][p]:.2f}"
    )
    hits = []
    for k, z in zs.items():
        top = int(np.argmax(np.abs(z)))
        print(f"   {k}: max |z| {abs(z[top]):.2f} at period {top + 1}; z {np.round(z, 2).tolist()}", flush=True)
        hits += [f"{k} period {i + 1} z {z[i]:.2f}" for i in np.flatnonzero(np.abs(z) >= Z)]
    english = np.array([r for w in e6.english() for r in w])
    found = 0
    for _ in range(PLANTS):
        name = str(rng.choice(list(units)))
        c, period = plant(n=len(units[name]), english=english, rng=rng)
        z = zscores(real=columns(c=c[None, :])[0], null=columns(c=copies(c=c, rng=rng)))
        found += z[period - 1] >= Z
        print(f"   control in {name}: period {period}, z there {z[period - 1]:.2f}", flush=True)
    gate = found >= GATE
    print(f"power gate: found {found} of {PLANTS}; {'passed' if gate else 'void'}")
    print(f"hits: {(hits if gate else 'gate failed') or 'none'}; finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
