"""Round #280: the IoC of the runes at prime (from 0 and from 1) and Fibonacci indices, over all unsolved runes, each
segment and each page, as z against rune shuffles, with a family-wise line and a planted message at prime indices.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.prime_index_ioc
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp

REPS, Q, MIN = 200, 0.99, 20
PRIMES = np.array(lp.primes(3000))
FIB = np.array(sorted({1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765, 10946}))
SELECTIONS = {"prime from 0": PRIMES, "prime from 1": PRIMES - 1, "Fibonacci": FIB}
TEXTS = lp.IDDQD.read_text(encoding="utf-8")
TEXTS = TEXTS[TEXTS.index("\n\n", TEXTS.index("Page")) :].split("$")[:-1]


def ioc(x: np.ndarray) -> np.ndarray:
    """Return the IoC x 29 of rune selections along the last axis."""
    counts = np.stack([(x == r).sum(axis=-1) for r in range(lp.N)], axis=-1)
    m = x.shape[-1]
    return (counts * (counts - 1)).sum(axis=-1) / (m * (m - 1)) * lp.N


def cells(units: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """List each unit and index selection with at least the minimum runes."""
    out = []
    for name, r in units.items():
        for sel, idx in SELECTIONS.items():
            idx = idx[idx < len(r)]
            if len(idx) >= MIN:
                out.append((f"{name}, {sel}", r, idx))
    return out


def zscores(cs: list[tuple[str, np.ndarray, np.ndarray]], *, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return the real and shuffled z of each cell against rune shuffles."""
    real, null = [], []
    for _, r, idx in cs:
        sh = rng.permuted(np.tile(r, (REPS, 1)), axis=1)
        n = ioc(sh[:, idx])
        mu, sd = n.mean(), n.std() or 1.0
        real.append((ioc(r[idx]) - mu) / sd)
        null.append((n - mu) / sd)
    return np.array(real), np.array(null)


def main() -> None:
    """Test prime and Fibonacci indices over all runes, segments and pages with a plant."""
    rng = np.random.default_rng(280)
    units = {}
    for i in lp.UNSOLVED:
        pages = [np.array([lp.IDX[c] for c in pg if c in lp.IDX]) for pg in TEXTS[i].split("%")]
        units[f"segment {i}"] = np.concatenate(pages)
        units |= {f"segment {i} page {n}": pg for n, pg in enumerate(pages) if len(pg)}
    units["all unsolved"] = np.concatenate([units[f"segment {i}"] for i in lp.UNSOLVED])
    cs = cells(units=units)
    real, null = zscores(cs=cs, rng=rng)
    line = float(np.quantile(null.max(axis=0), Q))
    plant = units["segment 9"].copy()
    plain = [r for w in lp.plain_segments()[3] for r in w]
    idx = PRIMES[len(plant) > PRIMES][: len(plain)]
    plant[idx] = (28 - np.array(plain[: len(idx)])) % lp.N
    pz = zscores(cs=[("plant", plant, idx)], rng=rng)[0][0]
    print(f"python {sys.version.split()[0]}; units {len(units)}; cells {len(cs)}; plant runes {len(idx)}", flush=True)
    print(f"   control z {pz:.2f} against line {line:.2f}: passes {pz > line}")
    print(
        f"#280 prime and Fibonacci positions: real max z {real.max():.2f}, line {line:.2f}; hits {int((real > line).sum())}"
    )
    for k in np.argsort(-real)[:5]:
        print(f"   z {real[k]:+.2f} {cs[k][0]} ({len(cs[k][2])} runes)")


if __name__ == "__main__":
    main()
