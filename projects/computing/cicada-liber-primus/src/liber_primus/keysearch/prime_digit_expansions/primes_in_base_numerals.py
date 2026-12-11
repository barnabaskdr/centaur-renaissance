"""Round #306: successive primes p, or p − 1, written in base 29 and concatenated either digit order, as a running key
at offsets to 4,999 through #290's prefilter and skip beam on the eight heads and permuted copies, with a plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.primes_in_base_numerals
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prime_digit_expansions.mersenne_digits import PLAIN, _work, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

LENGTH = 5600
_SIEVE = np.ones(20_000, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 142):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
P = np.flatnonzero(_SIEVE).tolist()
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def numeral(n: int) -> list[int]:
    """Return n's base-29 digits, most significant first."""
    out = []
    while n:
        n, d = divmod(n, lp.N)
        out.append(d)
    return out[::-1]


def streams() -> dict[str, np.ndarray]:
    """Return the concatenated base-29 numerals of p and p - 1 in either digit order."""
    out = {}
    for name, f in (("p", lambda p: p), ("p-1", lambda p: p - 1)):
        for order, g in (("most significant first", lambda d: d), ("least significant first", lambda d: d[::-1])):
            out[f"{name}, {order}"] = np.array([x for p in P for x in g(numeral(f(p)))][:LENGTH], dtype=np.int64)
    return out


def main() -> None:
    """Run the planted control, then search the heads and permuted copies and report."""
    keys = streams()
    name = "p, most significant first"
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys[name][1234:], off=0)
    ctrl = search(c=plant, keys={name: keys[name]}, model=HELD)[f"{name}, sign +1"][0]
    print(f"python {sys.version.split()[0]}; {keys[name][:12].tolist()}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#306 primes as base-29 numerals, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
