"""Round #420: RSA private exponents of successive primes as a key: d_n = e^-1 mod phi(p_n p_(n+1)), e of 65537, 3301,
1033 and 3, and the inverse of 3301 mod p_n, read mod 29 or as base-29 digits, through #304's skip search.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.rsa_private_exponents
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from math import gcd

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.rsa_keystreams.signature_integers import digits
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, search

SIZE = OFFSETS + NEED
P = [int(p) for p in lp.primes(6 * SIZE)]
EXPONENTS = (65537, 3301, 1033, 3)


def private(e: int) -> list[int]:
    """Pairs whose phi shares a factor with e have no exponent and are left out: most pairs for e = 3."""
    phis = [(p - 1) * (q - 1) for p, q in itertools.pairwise(P)]
    return [pow(e, -1, phi) for phi in phis if gcd(e, phi) == 1]


def read(xs: list[int], reading: str) -> np.ndarray:
    """Return the values read mod 29 or as base-29 digits, cut to SIZE."""
    if reading == "mod 29":
        return np.array([x % lp.N for x in xs[:SIZE]], dtype=np.int64)
    out: list[int] = []
    for x in xs:
        out += digits(n=x)
        if len(out) >= SIZE:
            break
    return np.array(out[:SIZE], dtype=np.int64)


def streams() -> dict[str, np.ndarray]:
    """Return the private-exponent key streams for every exponent and reading."""
    lists = {f"d of {e}": private(e) for e in EXPONENTS}
    lists["3301^-1 mod p_n"] = [pow(3301, -1, p) for p in P if p != 3301]
    return {f"{name} {r}": read(xs, r) for name, xs in lists.items() for r in ("mod 29", "base 29")}


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, print their reach and range, then search the heads."""
    ks = streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    rng = np.random.default_rng(420)
    names = ("d of 65537 mod 29", "d of 3 base 29", "3301^-1 mod p_n mod 29", "3301^-1 mod p_n base 29")
    best = -99.0
    for name in names:
        runs = []
        k = ks[name]
        print(f"{name}: length {len(k)}, ioc {lp.ioc(k):.3f}, head {k[:10].tolist()}", flush=True)
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, min(4000, len(k) - NEED)))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#420 RSA private exponents ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
