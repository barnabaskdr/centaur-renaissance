"""Round #499: page 56's rule moved off the primes, n or φ(n) over semiprimes, squarefree semiprimes and composites.
Each is the prime stream's nearest neighbour; φ of a semiprime is 29-free unless a factor is 1 mod 29 or 29 itself.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.semiprime_streams
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.prime_digit_expansions.concatenated_decimal_primes import cipher_ioc
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

LIMIT, N = 40_000, 29


def streams() -> dict[str, np.ndarray]:
    """Return n and φ(n) mod 29 over the semiprimes, squarefree semiprimes and composites."""
    omega, phi = np.zeros(LIMIT, np.int64), np.arange(LIMIT, dtype=np.int64)
    distinct = np.zeros(LIMIT, np.int64)
    for p in range(2, LIMIT):
        if distinct[p] == 0:
            distinct[p::p] += 1
            phi[p::p] -= phi[p::p] // p
            q = p
            while q < LIMIT:
                omega[q::q] += 1
                q *= p
    sets = {"semiprime": omega == 2, "squarefree semiprime": (omega == 2) & (distinct == 2), "composite": omega >= 2}
    out = {}
    for name, mask in sets.items():
        n = np.flatnonzero(mask)[:SIZE]
        out[f"n, {name}"], out[f"phi, {name}"] = n % N, phi[n] % N
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, then search the heads and permuted copies for hits."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(499)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        r = sorted(round(x, 3) for x in runs)
        print(
            f"controls {name}, cipher ioc {cipher_ioc(k):.4f}: {sum(x >= -4.5 for x in r)}, {r[0]}, {r[-1]}", flush=True
        )
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#499 semiprimes and composites ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
