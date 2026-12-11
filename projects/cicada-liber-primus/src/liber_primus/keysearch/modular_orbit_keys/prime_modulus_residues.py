"""Round #299: in-book numbers N reduced modulo successive primes, as (N mod p) mod 29 or floor(29(N mod p)/p), a
running key at offsets to 4,999 through #290's prefilter and skip beam on the eight heads and permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.modular_orbit_keys.prime_modulus_residues
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prime_digit_expansions.mersenne_digits import PLAIN, _work, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

COUNT = 5600
_SIEVE = np.ones(60_000, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 245):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
P = np.flatnonzero(_SIEVE)[:COUNT].tolist()
NUMBERS = {
    "3301*1033": 3301 * 1033,
    "1231507051321": 1231507051321,
    "845145127": 845145127,
    "1595277641": 1595277641,
    "3301^1033": 3301**1033,
    "3301^3301": 3301**3301,
    "page 56 hash": int.from_bytes(k1.DWH, "big"),
}
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def streams() -> dict[str, np.ndarray]:
    """Return each in-book number reduced modulo the successive primes, plain and scaled to 29."""
    out = {}
    for name, n in NUMBERS.items():
        r = [n % p for p in P]
        out[f"{name} mod p mod 29"] = np.array([x % lp.N for x in r], dtype=np.int64)
        out[f"{name} scaled"] = np.array([lp.N * x // p for x, p in zip(r, P, strict=True)], dtype=np.int64)
    return out


def main() -> None:
    """Plant a control on the page-56 hash stream, then search every head and report against it."""
    keys = streams()
    name = "page 56 hash mod p mod 29"
    ctrl = search(
        c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys[name][1234:], off=0), keys={name: keys[name]}, model=HELD
    )[f"{name}, sign +1"][0]
    print(f"python {sys.version.split()[0]}; primes to {P[-1]}; streams {len(keys)}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(
        label=f"#299 book numbers modulo successive primes, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl
    )


if __name__ == "__main__":
    main()
