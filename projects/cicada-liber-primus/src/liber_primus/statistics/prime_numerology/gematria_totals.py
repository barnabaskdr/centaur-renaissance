"""Round #272: the unsolved pages' and segments' Gematria totals (prime values and rune indices) tested for a prime
excess and for multiples of 1033 or 3301 against rune shuffles over the page layout, with a tuned-totals plant.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.prime_numerology.gematria_totals
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp

SHUFFLES, MIN, ALPHA = 2000, 20, 0.01 / 4
PV = np.array(lp.primes(lp.N))
PRIMES = set(lp.primes(5000))


def isprime(n: int) -> bool:
    """Return whether n is prime."""
    return n in PRIMES if n < 48_611 else all(n % p for p in lp.primes(250) if p * p <= n)


def layout() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the unsolved runes with their page and segment labels."""
    text = lp.IDDQD.read_text(encoding="utf-8")
    body = text[text.index("\n\n", text.index("Page")) :].split("$")[:-1]
    flat, page, seg, n = [], [], [], 0
    for si in lp.UNSOLVED:
        for pg in body[si].split("%"):
            rs = [lp.IDX[c] for c in pg if c in lp.IDX]
            if len(rs) >= MIN:
                page += [n] * len(rs)
                seg += [si] * len(rs)
                flat += rs
                n += 1
    return np.array(flat), np.array(page), np.array(seg)


def stats(flat: np.ndarray, page: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Return the prime shares and multiples of 1033 and 3301 over page and segment totals."""
    pt = np.bincount(page, weights=PV[flat]).astype(int)
    it = np.bincount(page, weights=flat).astype(int)
    st = np.array([int(PV[flat[seg == s]].sum()) for s in np.unique(seg)])
    every = np.r_[pt, st]
    return np.array(
        [
            np.mean([isprime(int(x)) for x in pt]),
            np.mean([isprime(int(x)) for x in it]),
            np.mean([isprime(int(x)) for x in st]),
            sum(x % 1033 == 0 or x % 3301 == 0 for x in every),
        ]
    )


def test(flat: np.ndarray, page: np.ndarray, seg: np.ndarray, rng: np.random.Generator) -> tuple:
    """Return the real statistics, the shuffle means and the p-values."""
    real = stats(flat=flat, page=page, seg=seg)
    null = np.array([stats(flat=rng.permutation(flat), page=page, seg=seg) for _ in range(SHUFFLES)])
    p = ((null >= real).sum(axis=0) + 1) / (SHUFFLES + 1)
    return real, null.mean(axis=0), p


def tune(flat: np.ndarray, *, page: np.ndarray) -> np.ndarray:
    """Adjust runes so that page totals are prime for the plant."""
    out = flat.copy()
    for g in np.unique(page):
        idx = np.flatnonzero(page == g)
        total = int(PV[out[idx]].sum())
        if isprime(total):
            continue
        j = idx[0]
        for r in range(lp.N):
            if isprime(total - int(PV[out[j]]) + int(PV[r])):
                out[j] = r
                break
    return out


def main() -> None:
    """Test the totals against shuffles and the tuned-totals plant."""
    rng = np.random.default_rng(272)
    flat, page, seg = layout()
    print(f"python {sys.version.split()[0]}; runes {len(flat)}; pages {page.max() + 1}; segments {len(np.unique(seg))}")
    names = (
        "prime share, page prime totals",
        "prime share, page index totals",
        "prime share, segment totals",
        "totals divisible by 1033 or 3301",
    )
    real, mean, p = test(flat=tune(flat=flat, page=page), page=page, seg=seg, rng=rng)
    print(
        f"   control: page prime totals share {real[0]:.3f} (null {mean[0]:.3f}), p {p[0]:.4f}; passes {p[0] < ALPHA}"
    )
    real, mean, p = test(flat=flat, page=page, seg=seg, rng=rng)
    for n, r, m, q in zip(names, real, mean, p, strict=True):
        print(f"#272 {n}: {r:.3f} against null mean {m:.3f}; p {q:.4f}; departs {q < ALPHA}")
    print(f"#272 any departs {bool((p < ALPHA).any())}")


if __name__ == "__main__":
    main()
