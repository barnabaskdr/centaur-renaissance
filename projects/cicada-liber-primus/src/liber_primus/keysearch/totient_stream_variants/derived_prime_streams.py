"""Round #402: three streams derived from the primes, phi(p_n p_(n+1)), phi(phi(p_n)) and floor(2 pi p_n), mod 29,
through #304's skip search on the eight heads, with ten plants per stream.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.derived_prime_streams
"""

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, search

P = np.array(lp.primes(OFFSETS + NEED + 1), dtype=np.int64)


def phi(n: int) -> int:
    """Return Euler's totient of n by trial division."""
    out, m, q = n, n, 2
    while q * q <= m:
        if m % q == 0:
            out -= out // q
            while m % q == 0:
                m //= q
        q += 1
    return out - out // m if m > 1 else out


def streams() -> dict[str, np.ndarray]:
    """Return the three derived prime streams mod 29."""
    return {
        "phi(p_n p_(n+1))": ((P[:-1] - 1) * (P[1:] - 1)) % lp.N,
        "phi(phi(p_n))": np.array([phi(int(p) - 1) if p > 2 else 1 for p in P[:-1]]) % lp.N,
        "floor(2 pi p_n)": np.array([math.floor(2 * math.pi * int(p)) for p in P[:-1]]) % lp.N,
    }


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def plants(ks: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, list[float]]:
    """Return ten planted-control scores per stream."""
    out: dict[str, list[float]] = {}
    for name, k in ks.items():
        out[name] = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            out[name].append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
    return out


def main() -> None:
    """Plant ten controls per stream, then search the heads and permuted copies for hits."""
    ks = streams()
    runs = plants(ks, np.random.default_rng(402))
    print(f"python {sys.version.split()[0]}; streams {list(ks)}", flush=True)
    for name, r in runs.items():
        print(f"controls {name}: {sorted(round(v, 3) for v in r)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(
        label=f"#402 derived prime streams ({len(rows)} searches)", rows=rows, ctrl=max(max(r) for r in runs.values())
    )


if __name__ == "__main__":
    main()
