"""Round #507: page 56's stream with the values reversed: decimal or binary digits of p or φ(p), and φ of reversed p.
3301 and 1033, 761 and 167 are reversal pairs. A trailing zero of φ(p) drops, so a reversal keeps no fixed width.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.reversed_value_primes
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
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N = 29


def rev(x: int, base: int) -> int:
    """Return x with its decimal or binary digits reversed."""
    return int(str(x)[::-1]) if base == 10 else int(bin(x)[:1:-1], 2)


def totients(limit: int) -> np.ndarray:
    """Return Euler's totient of every integer below the limit, by sieve."""
    phi = np.arange(limit, dtype=np.int64)
    for p in range(2, limit):
        if phi[p] == p:
            phi[p::p] -= phi[p::p] // p
    return phi


def streams() -> dict[str, np.ndarray]:
    """Return the six reversed-value streams mod 29."""
    ps = P[:SIZE].tolist()
    r10, r2 = [rev(p, 10) for p in ps], [rev(p, 2) for p in ps]
    phi = totients(max(*r10, *r2) + 1)
    return {
        "rev10 p": np.array(r10, dtype=np.int64) % N,
        "rev10 phi": np.array([rev(p - 1, 10) for p in ps], dtype=np.int64) % N,
        "phi rev10 p": phi[r10] % N,
        "rev2 p": np.array(r2, dtype=np.int64) % N,
        "rev2 phi": np.array([rev(p - 1, 2) for p in ps], dtype=np.int64) % N,
        "phi rev2 p": phi[r2] % N,
    }


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, then search the heads and permuted copies for hits."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(507)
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
    k1.report(label=f"#507 reversed primes ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
