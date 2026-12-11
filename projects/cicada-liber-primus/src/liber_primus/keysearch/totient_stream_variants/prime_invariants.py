"""Round #467: per-prime invariants other than φ as the key, the Wilson quotient, the class number of Q(sqrt(-p)) and
the sum of the quadratic residues mod p, each mod 29, read through #442's search after each key's expected cipher
IoC.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.prime_invariants
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit, prange

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N = lp.N
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))


@njit(cache=True, parallel=True)
def wilson(ps):
    """Return the Wilson quotient ((p-1)! + 1) / p mod 29 for each prime, in parallel."""
    out = np.zeros(len(ps), np.int64)
    for i in prange(len(ps)):
        p, m, x = ps[i], ps[i] * ps[i], 1
        for a in range(2, p):
            x = x * a % m
        out[i] = ((x + 1) % m) // p % N
    return out


@njit(cache=True, parallel=True)
def class_number(ps):
    """Reduced forms (a, b, c) of discriminant −p or −4p, the field's discriminant."""
    out = np.zeros(len(ps), np.int64)
    for i in prange(len(ps)):
        p = ps[i]
        d = p if p % 4 == 3 else 4 * p
        h, b = 0, d & 1
        while 3 * b * b <= d:
            q = (b * b + d) // 4
            a = max(b, 1)
            while a * a <= q:
                if q % a == 0:
                    c = q // a
                    h += 1 if b == 0 or a in (b, c) else 2
                a += 1
            b += 2
        out[i] = h % N
    return out


@njit(cache=True, parallel=True)
def residue_sum(ps):
    """Return the sum of the distinct quadratic residues mod 29 for each prime, in parallel."""
    out = np.zeros(len(ps), np.int64)
    for i in prange(len(ps)):
        p, s = ps[i], 0
        seen = np.zeros(p, np.bool_)
        for a in range(1, p // 2 + 1):
            x = a * a % p
            if not seen[x]:
                seen[x] = True
                s += x
        out[i] = s % N
    return out


def streams() -> dict[str, np.ndarray]:
    """Return the Wilson quotient, class number and residue-sum streams."""
    ps = np.array(P[:SIZE], dtype=np.int64)
    return {"wilson": wilson(ps), "class number": class_number(ps), "residue sum": residue_sum(ps)}


def cipher_ioc(k: np.ndarray) -> float:
    """Return the expected cipher IoC of the solved text under the key's rune frequencies."""
    key = np.bincount(k, minlength=N) / len(k)
    c = np.array([SOLVED[(i - np.arange(N)) % N] @ key for i in range(N)])
    return float(N * c @ c)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, then search the heads and permuted copies for hits."""
    ks = streams()
    h = ks["class number"][:8].tolist()
    print(f"class numbers of the first primes mod 29: {h}", flush=True)
    rng = np.random.default_rng(467)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        r = sorted(round(x, 3) for x in runs)
        print(f"controls {name}, ioc {lp.ioc(k):.3f}, cipher ioc {cipher_ioc(k):.4f}: {r}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#467 per-prime invariants ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
