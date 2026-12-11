"""Round #329: φ(p) and p mod 29 over the 5,600 primes after 3301*1033, 3301^2, 1033^2, 3301, 845145127 and 1595277641,
through #304's prefilter and skip beam at offsets to 4,999 on the eight heads and permuted copies, with a plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.large_start_primes
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, _work, search

COUNT = 5600
STARTS = {"3301*1033": 3301 * 1033, "3301^2": 3301**2, "1033^2": 1033**2, "3301": 3301, "845145127": 845145127}
STARTS["1595277641"] = 1595277641


def after(n: int) -> np.ndarray:
    """Return the first COUNT primes above n, by a segmented sieve."""
    span = int(COUNT * math.log(n) * 1.5) + 1000
    small = np.ones(math.isqrt(n + span) + 1, dtype=bool)
    small[:2] = False
    for q in range(2, math.isqrt(len(small)) + 1):
        if small[q]:
            small[q * q :: q] = False
    win = np.ones(span, dtype=bool)
    for q in np.flatnonzero(small):
        first = max(q * q, (n + 1 + q - 1) // q * q)
        win[first - n - 1 :: q] = False
    p = np.flatnonzero(win) + n + 1
    if len(p) < COUNT:
        raise ValueError(f"window after {n} holds {len(p)} primes")
    return p[:COUNT].astype(np.int64)


def main() -> None:
    """Plant a control, then search every head and permuted copy over a pool."""
    keys = {}
    for name, n in STARTS.items():
        p = after(n=n)
        keys[f"phi(p) after {name}"], keys[f"p after {name}"] = (p - 1) % lp.N, p % lp.N
        print(f"   first primes after {name}: {p[:3].tolist()}", flush=True)
    name = "phi(p) after 3301*1033"
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys[name], off=0)
    ctrl = search(c=plant, keys={name: keys[name]}, model=HELD)[f"{name}, sign +1"][0]
    print(f"python {sys.version.split()[0]}; streams {len(keys)}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#329 page 56's stream from book-number primes ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
