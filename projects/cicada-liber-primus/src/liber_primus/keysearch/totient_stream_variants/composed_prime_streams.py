"""Round #522: composed prime streams (φ of running sums, φ(p_n + p_(n+1)), higher differences of p_n) and the state of
two prime machines (Conway's PRIMEGAME, Rowland's gcd recurrence), mod 29, through #442's skip search on the heads.
A stream outside #456's cipher-IoC band is marked, not searched.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.composed_prime_streams
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from math import gcd

import numpy as np

from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.prime_digit_expansions.concatenated_decimal_primes import cipher_ioc
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N, BAND = 29, 1.0013  # #451's band top for the expected cipher IoC
PRIMEGAME = [
    Fraction(a, b)
    for a, b in (
        (17, 91), (78, 85), (19, 51), (23, 38), (29, 33), (77, 29), (95, 23), (77, 19), (1, 17), (11, 13), (13, 11),
        (15, 2), (1, 7), (55, 1),
    )
]  # fmt: skip


def primegame(n: int) -> list[int]:
    """Conway's fourteen fractions from 2: each state is the product of the first fraction giving an integer."""
    s, out = 2, []
    while len(out) < n:
        s = next(int(s * f) for f in PRIMEGAME if (s * f).denominator == 1)
        out.append(s)
    return out


def rowland(n: int) -> tuple[list[int], list[int]]:
    """a(1) = 7, a(k) = a(k−1) + gcd(k, a(k−1)); returns the values and their differences (1s and primes)."""
    a = [7]
    for k in range(2, n + 2):
        a.append(a[-1] + gcd(k, a[-1]))
    return a[1:], [y - x for x, y in itertools.pairwise(a)]


def phi(x: int) -> int:
    """Return Euler's totient of x by trial division over the stored primes."""
    out = x
    for p in P.tolist():
        if p * p > x:
            break
        if x % p == 0:
            out -= out // p
            while x % p == 0:
                x //= p
    return out - out // x if x > 1 else out


def streams() -> dict[str, np.ndarray]:
    """Return the composed prime streams, the differences and the Rowland and PRIMEGAME states."""
    ps = P[: SIZE + 4].astype(object)
    run = np.cumsum(ps)
    pair = ps[:-1] + ps[1:]
    d = ps
    out = {
        "phi running sum p": [phi(int(x)) for x in run[:SIZE]],
        "phi running sum phi(p)": [phi(int(x)) for x in np.cumsum(ps - 1)[:SIZE]],
        "phi(p_n + p_n+1)": [phi(int(x)) for x in pair[:SIZE]],
    }
    for order in (2, 3, 4):
        d = np.diff(d)
        out[f"difference {order}"] = d[:SIZE]
    rv, rd = rowland(60 * SIZE)
    out["Rowland a(n)"] = np.array(rv[:SIZE], dtype=object)
    out["Rowland differences"] = np.array(rd[:SIZE], dtype=object)
    out["Rowland primes (differences > 1)"] = np.array([x for x in rd if x > 1][:SIZE], dtype=object)
    pg = primegame(SIZE)
    out["PRIMEGAME state"] = np.array(pg, dtype=object)
    return {k: (np.array([int(x) for x in v], dtype=object) % N).astype(np.int64) for k, v in out.items()}


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Mark streams outside the IoC band, plant controls, then search the rest."""
    every = streams()
    ks, rng, best = {}, np.random.default_rng(522), -99.0
    for name, k in every.items():
        ioc = cipher_ioc(k)
        if len(k) < SIZE or ioc > BAND:
            print(f"{name}: length {len(k)}, cipher ioc {ioc:.4f}: outside, not searched", flush=True)
            continue
        ks[name] = k
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        r = sorted(round(x, 3) for x in runs)
        print(f"controls {name}, cipher ioc {ioc:.4f}: {sum(x >= -4.5 for x in r)}, {r[0]}, {r[-1]}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#522 composed primes and prime machines ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
