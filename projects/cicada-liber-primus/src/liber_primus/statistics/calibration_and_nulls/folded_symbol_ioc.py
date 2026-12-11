"""Round #388: a doublet-free stage over M symbols folded to 29 runes, the fold rotating per unit. Pooled unit IoC
should read 29 * (29 - e + 4e) / M^2 for e = M - 29, against global rune shuffles and folded plants.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.calibration_and_nulls.folded_symbol_ioc
"""

import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS, units

MS, PLANTS, SHUFFLES = (30, 31, 32, 33), 20, 1000


def pooled(c: np.ndarray, u: np.ndarray) -> float:
    """Return the pooled within-unit IoC of the runes, scaled by 29."""
    n = np.bincount(u * lp.N + c, minlength=(int(u.max()) + 1) * lp.N)
    size = np.bincount(u)
    return 29 * float((n * (n - 1)).sum()) / float((size * (size - 1)).sum())


def plant(u: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """A doublet-free stream of m symbols, each unit folding it through its own random map onto the 29 runes."""
    steps = rng.integers(1, m, len(u))
    inner = (rng.integers(0, m) + np.cumsum(steps)) % m
    out = np.empty(len(u), dtype=np.int64)
    for unit in range(int(u.max()) + 1):
        where = u == unit
        fold = rng.permutation(m)
        table = np.empty(m, dtype=np.int64)
        table[fold[: lp.N]] = rng.permutation(lp.N)
        table[fold[lp.N :]] = table[fold[: m - lp.N]]
        out[where] = table[inner[where]]
    return out


def distinct(c: np.ndarray, u: np.ndarray, m: int) -> tuple[int, int]:
    """Units whose doublets take more values than the fold allows, and units with any doublet."""
    same = np.flatnonzero(c[1:] == c[:-1])
    vals: dict[int, set[int]] = {}
    for j in same:
        if u[j] == u[j + 1]:
            vals.setdefault(int(u[j]), set()).add(int(c[j]))
    return sum(len(v) > m - lp.N for v in vals.values()), len(vals)


def main() -> None:
    """Compare each unit level's pooled IoC with shuffles and the folded plants."""
    rng = np.random.default_rng(388)
    c, tags = [], {}
    base = 0
    for i in lp.UNSOLVED:
        r, seg = units(TEXTS[i])
        c += r
        for key, vals in seg.items():
            tags.setdefault(key, []).extend(v + base for v in vals)
        base += 100_000
    c = np.array(c)
    levels = {}
    for key, vals in tags.items():
        _, levels[key] = np.unique(np.array(vals), return_inverse=True)
    print(
        f"python {sys.version.split()[0]}; runes {len(c)}; units { {k: int(v.max()) + 1 for k, v in levels.items()} }"
    )
    real_shown = not os.environ.get("CONTROLS_ONLY")
    for key, u in levels.items():
        null = np.array([pooled(rng.permutation(c), u) for _ in range(SHUFFLES)])
        line = float(np.quantile(null, 0.999))
        print(f"{key}: null mean {null.mean():.4f} sd {null.std():.4f} line {line:.4f}", flush=True)
        for m in MS:
            ps = [plant(u, m, rng) for _ in range(PLANTS)]
            vals = [pooled(p, u) for p in ps]
            d = np.mean([np.sum(p[1:] == p[:-1]) for p in ps])
            mid = (null.mean() + min(vals)) / 2
            over = np.mean([distinct(p, u, m)[0] for p in ps])
            print(
                f"   M {m}: plants {min(vals):.4f}-{max(vals):.4f}, doublets {d:.0f}, over-count {over:.1f}, "
                f"midline {mid:.4f}, power {sum(v > line for v in vals)} of {PLANTS}",
                flush=True,
            )
            if real_shown:
                print(f"      real {pooled(c, u):.4f}; units over {distinct(c, u, m)}", flush=True)


if __name__ == "__main__":
    main()
