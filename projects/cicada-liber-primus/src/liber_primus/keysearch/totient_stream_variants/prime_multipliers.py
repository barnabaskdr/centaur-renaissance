"""Round #313: a*p_n and a*φ(p_n) mod 29 over the first 5,600 primes, a = 2-14 (signs cover 29 - a), as a running key
at offsets to 4,999 through #304's prefilter and skip beam on the eight heads and permuted copies, with a plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.prime_multipliers
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, _work, search

_SIEVE = np.ones(60_000, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 245):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
P = np.flatnonzero(_SIEVE)[:5600].astype(np.int64)


def streams() -> dict[str, np.ndarray]:
    """Return the multiples of p and φ(p) for a from 2 to 14, mod 29."""
    return {f"{a}·{f}": (a * base) % lp.N for a in range(2, 15) for f, base in (("p", P), ("phi(p)", P - 1))}


def main() -> None:
    """Plant a 7*φ(p) control, then search every head and permuted copy over a pool."""
    keys = streams()
    name = "7·phi(p)"
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys[name][1234:], off=0)
    ctrl = search(c=plant, keys={name: keys[name]}, model=HELD)[f"{name}, sign +1"][0]
    print(f"python {sys.version.split()[0]}; streams {len(keys)} of {len(P)}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#313 multiples of the prime streams, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
