"""Round #497: page 56's stream decimated, φ or p of p_(s*n), stride s from the book's numbers or the alphabet, and of
p_(n^2). A one-line change to the generator that filtered primes and offsets (#296) never made.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.strided_prime_stream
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

STRIDES, LIMIT, N = (29, 167, 761, 1033, 3301), 560_000_000, 29


def primes(limit: int) -> np.ndarray:
    """Return all primes below the limit, by sieve."""
    s = np.ones(limit, bool)
    s[:2] = False
    for i in range(2, int(limit**0.5) + 1):
        if s[i]:
            s[i * i :: i] = False
    return np.flatnonzero(s)


def streams() -> dict[str, np.ndarray]:
    """Return p and φ at each stride and at square indices, mod 29."""
    ps = np.array(primes(LIMIT), dtype=np.int64)
    n = np.arange(1, SIZE + 1)
    idx = {f"s {s}": s * n for s in STRIDES} | {"n squared": n**2}
    out = {}
    for name, at in idx.items():
        q = ps[at - 1]
        out[f"p, {name}"], out[f"phi, {name}"] = q % N, (q - 1) % N
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, then search the heads and permuted copies for hits."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(497)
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
    k1.report(label=f"#497 decimated primes ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
