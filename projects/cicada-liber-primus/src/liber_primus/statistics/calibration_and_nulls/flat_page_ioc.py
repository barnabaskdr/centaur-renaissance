"""Round #389: is pooled unit IoC below what the doublet shortage alone gives? Difference-permuted and doublet-matched
uniform nulls, against plaintext at solved shares under uniform keys and keys dealt from balanced decks.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.calibration_and_nulls.flat_page_ioc
"""

import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.calibration_and_nulls.folded_symbol_ioc import pooled
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS, units

LEVELS, NULLS, PLANTS, SKIP = ("clause", "sentence", "page", "segment"), 2000, 20, 0.81
ALPHA = 0.01 / len(LEVELS)


def dperm(c: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return the sequence rebuilt from its randomly permuted differences."""
    return (c[0] + np.r_[0, np.cumsum(rng.permutation(np.diff(c)))]) % lp.N


def matched(c: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform runes with the real doublet count at random pairs and no others."""
    steps = rng.integers(1, lp.N, len(c) - 1)
    steps[rng.choice(len(steps), int(np.sum(np.diff(c) == 0)), replace=False)] = 0
    return (rng.integers(lp.N) + np.r_[0, np.cumsum(steps)]) % lp.N


def plant(size: int, deck: int, share: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Solved-share plaintext under a key dealt from shuffled balanced decks (0 for iid), skipping 81% of doublets."""
    p = rng.choice(lp.N, size, p=share)
    n = size * 2
    k = rng.integers(0, lp.N, n)
    if deck:
        k = np.concatenate([rng.permutation(np.arange(deck) % lp.N) for _ in range(n // deck + 1)])
    u = rng.random(n)
    c, at = np.empty(size, dtype=np.int64), 0
    for i in range(size):
        c[i] = (p[i] + k[at]) % lp.N
        at += 1
        if i and c[i] == c[i - 1] and u[at] < SKIP:
            c[i] = (p[i] + k[at]) % lp.N
            at += 1
    return c


def main() -> None:
    """Compare each unit level's pooled IoC with the nulls and the plaintext plants."""
    rng = np.random.default_rng(389)
    c, tags, base = [], {k: [] for k in LEVELS}, 0
    for i in lp.UNSOLVED:
        r, seg = units(TEXTS[i])
        c += r
        for key in LEVELS:
            tags[key].extend(v + base for v in seg[key])
        base += 100_000
    c = np.array(c)
    levels = {k: np.unique(np.array(v), return_inverse=True)[1] for k, v in tags.items()}
    plain = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    share = np.bincount(plain, minlength=lp.N) / len(plain)
    print(f"python {sys.version.split()[0]}; runes {len(c)}; doublets {int(np.sum(np.diff(c) == 0))}; alpha {ALPHA}")
    plants = {d: [plant(len(c), d, share, rng) for _ in range(PLANTS)] for d in (0, 29, 58, 290)}
    for key, u in levels.items():
        for name, draw in (("diff", dperm), ("matched", matched)):
            null = np.array([pooled(draw(c, rng), u) for _ in range(NULLS)])
            line = float(np.quantile(null, ALPHA))
            print(f"{key} {name}: null {null.mean():.4f} sd {null.std():.4f} line {line:.4f}", flush=True)
            for d, ps in plants.items():
                vals = [pooled(p, u) for p in ps]
                print(
                    f"   deck {d}: {np.mean(vals):.4f}, below line {sum(v < line for v in vals)} of {PLANTS}",
                    flush=True,
                )
            if not os.environ.get("CONTROLS_ONLY"):
                real = pooled(c, u)
                print(f"   real {real:.4f}, p {float(np.mean(null <= real)):.4f}", flush=True)


if __name__ == "__main__":
    main()
