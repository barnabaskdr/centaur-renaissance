"""Round #410: an RSA counter keystream, k_n = x_n^e mod N, x_n = n, p_n or phi(p_n), N = 3301*1033 or 3301's moduli,
read mod 29 or as base-29 digits, through #304's skip search on the eight heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.rsa_counter_keystream
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.rsa_keystreams.rsa_modulus_keys import moduli
from liber_primus.keysearch.rsa_keystreams.signature_integers import digits
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, search

SIZE = OFFSETS + NEED
EXPONENTS = (7, 13, 17, 257, 3301, 1033, 65537)
SMALL, PHI = 3301 * 1033, 3300 * 1032
P = [int(p) for p in lp.primes(SIZE)]
SOURCES = {"n": list(range(1, SIZE + 1)), "p_n": P, "phi(p_n)": [p - 1 for p in P]}


def values(xs: list[int], e: int, n: int, reading: str) -> np.ndarray:
    """Return x^e mod n for each x, read mod 29 or as base-29 digits."""
    if reading == "mod 29":
        return np.array([pow(x, e, n) % lp.N for x in xs], dtype=np.int64)
    out: list[int] = []
    for x in xs:
        out += digits(n=pow(x, e, n))
        if len(out) >= SIZE:
            break
    return np.array(out[:SIZE], dtype=np.int64)


def streams() -> dict[str, np.ndarray]:
    """Return the counter key streams for every modulus, exponent, source and reading."""
    forms = [("3301*1033", SMALL, e) for e in EXPONENTS]
    forms += [("3301*1033 inverse", SMALL, pow(e, -1, PHI)) for e in EXPONENTS]
    forms += [(m, n, e) for m, n in moduli().items() for e in EXPONENTS]
    return {
        f"{m} e {e} {s} {r}": values(xs, e, n, r)
        for m, n, e in forms
        for s, xs in SOURCES.items()
        for r in ("mod 29", "base 29")
    }


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, print their reach and range, then search the heads."""
    ks = streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    rng = np.random.default_rng(410)
    names = ("3301*1033 e 7 p_n mod 29", "3301*1033 e 7 p_n base 29")
    names += ("primary e 65537 phi(p_n) mod 29", "primary e 65537 phi(p_n) base 29")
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
    k1.report(label=f"#410 RSA counter ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
