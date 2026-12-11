"""Round #487: the prime stream after Perl's default string sort, 101, 103, 107, 11, 13, by accident or design. Each
bound gives a different list; p, φ of the sorted primes, and φ values sorted as strings, each ascending or reversed.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.perl_string_sorted_primes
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

BOUNDS, N = (10**4, 10**5, 10**6, 10**7), 29


def primes(limit: int) -> list[int]:
    """Return the primes below limit by sieve."""
    s = np.ones(limit, bool)
    s[:2] = False
    for i in range(2, int(limit**0.5) + 1):
        if s[i]:
            s[i * i :: i] = False
    return np.flatnonzero(s).tolist()


def streams() -> dict[str, np.ndarray]:
    """Return the string-sorted prime key streams for each bound, form and direction."""
    out, every = {}, primes(max(BOUNDS))
    for b in BOUNDS:
        ps = every[: int(np.searchsorted(every, b))]
        byp, byphi = sorted(ps, key=str), sorted((p - 1 for p in ps), key=str)
        for name, seq in (("p", byp), ("phi of sorted p", [p - 1 for p in byp]), ("sorted phi", byphi)):
            # A list shorter than the search's window repeats, as a script cycling its key would.
            out[f"{name}, bound {b}"] = np.resize(np.array(seq[: SIZE * 2], dtype=np.int64) % N, SIZE)
            out[f"{name}, bound {b}, reversed"] = np.resize(np.array(seq[::-1][: SIZE * 2], dtype=np.int64) % N, SIZE)
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, print their reach and range, then search the heads."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(487)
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
    k1.report(label=f"#487 Perl string sort ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
