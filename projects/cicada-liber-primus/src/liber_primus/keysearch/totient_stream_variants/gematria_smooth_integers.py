"""Round #489: φ(n) or n over the integers whose prime factors are all Gematria primes, 2 to 109, page 56's stream with
the alphabet choosing the integers. Squarefree n too. The multiples of 59 add zeros, since 58 = 2 x 29.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.gematria_smooth_integers
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.prime_digit_expansions.concatenated_decimal_primes import cipher_ioc
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

GP = lp.primes(lp.N)


def streams() -> dict[str, np.ndarray]:
    """Return the φ(n), n and squarefree streams over the Gematria-smooth integers mod 29."""
    ns, phis, squarefree = [], [], []
    n = 0
    while len(squarefree) < SIZE:
        n += 1
        m, phi, once = n, n, True
        for p in GP:
            if m % p == 0:
                phi -= phi // p
                m //= p
                if m % p == 0:
                    once = False
                while m % p == 0:
                    m //= p
        if m == 1:
            ns.append(n)
            phis.append(phi)
            if once:
                squarefree.append((n, phi))
    a, b = np.array(squarefree, dtype=np.int64).T
    return {
        "n": np.array(ns[:SIZE], dtype=np.int64) % lp.N,
        "phi(n)": np.array(phis[:SIZE], dtype=np.int64) % lp.N,
        "squarefree n": a % lp.N,
        "phi(squarefree n)": b % lp.N,
    }


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, then search the heads and permuted copies for hits."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(489)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        r = sorted(round(x, 3) for x in runs)
        share = float((k == 0).mean())
        print(
            f"controls {name}, zero share {share:.4f}, cipher ioc {cipher_ioc(k):.4f}: "
            f"{sum(x >= -4.5 for x in r)}, {r[0]}, {r[-1]}",
            flush=True,
        )
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#489 Gematria-smooth integers ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
