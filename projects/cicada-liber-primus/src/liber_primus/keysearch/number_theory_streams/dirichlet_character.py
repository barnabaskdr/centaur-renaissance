"""Round #593: an order-29 Dirichlet character as the key, k = a ind(x^((P-1)/29) mod P) mod 29 for each prime P = 1
mod 29 below 10^5, x the n-th prime or n, a in 1..14 (a and -a meet under the two signs); #304's prefilter and skip
beam to offsets 4,999 on the eight heads and permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.dirichlet_character
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.rsa_keystreams.blum_micali_orbits import roots
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import primorial_keystream as r304

PMAX, SCALES = 10**5, range(1, 15)
LENGTH = r304.OFFSETS + r304.NEED


def characters(p: int, *, xs: np.ndarray) -> np.ndarray:
    """Return ind(x^((p-1)/29)) against the least primitive root's omega, and 0 where p divides x (chi = 0)."""
    omega = pow(roots(p)[0], (p - 1) // 29, p)
    table = {pow(omega, j, p): j for j in range(29)}
    return np.array([table[pow(int(x), (p - 1) // 29, p)] if x % p else 0 for x in xs], dtype=np.int64)


def _sieve(n: int) -> np.ndarray:
    s = np.ones(n, dtype=bool)
    s[:2] = False
    for q in range(2, int(n**0.5) + 1):
        if s[q]:
            s[q * q :: q] = False
    return s


def streams() -> dict[str, np.ndarray]:
    """Return the scaled character-index keys for each prime P, input sequence and multiplier."""
    ps = [int(p) for p in np.flatnonzero(_sieve(PMAX)) if p % 29 == 1]
    inputs = {"p_n": np.array(lp.primes(LENGTH), dtype=np.int64), "n": np.arange(1, LENGTH + 1)}
    out = {}
    for p in ps:
        for xname, xs in inputs.items():
            ind = characters(p=p, xs=xs)
            for a in SCALES:
                out[f"P {p} x {xname} a {a}"] = a * ind % lp.N
    return out


def check() -> bool:
    """Return whether ind is completely multiplicative, ind(xy) = ind(x) + ind(y) mod 29, for x, y < 70 at three P."""
    ok = True
    ps = [int(p) for p in np.flatnonzero(_sieve(PMAX)) if p % 29 == 1]
    for p in (ps[0], ps[len(ps) // 2], ps[-1]):
        ind = characters(p=p, xs=np.arange(1, 4901))
        pairs = [(x, y) for x in range(1, 70) for y in range(1, 70) if x * y % p]
        ok &= all(ind[x * y - 1] == (ind[x - 1] + ind[y - 1]) % lp.N for x, y in pairs)
    return bool(ok)


def _plant(item: tuple[str, np.ndarray, int]) -> float:
    name, k, off = item
    plant = k1.encipher(plain=r304.PLAIN[3][: d2.HEAD], k=k[off:], off=0)
    res = r304.search(c=plant, keys={name: k}, model=r304.HELD)
    return max(v[0] for v in res.values())


def main() -> None:
    """Plant ten controls, then search every stream on every head in chunks and report."""
    t = time.time()
    keys = streams()
    print(
        f"python {sys.version.split()[0]}; primes {len(keys) // 28}; streams {len(keys)}; check {check()}", flush=True
    )
    rng = np.random.default_rng(593)
    names = sorted(keys)
    plants = [(n, keys[n], int(rng.integers(0, r304.OFFSETS))) for n in rng.choice(names, 10, replace=False)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        ctrls = list(pool.map(_plant, plants))
        print(f"controls {[round(c, 3) for c in ctrls]}; found {sum(c >= d2.HIT for c in ctrls)} of 10", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        chunks = [{n: keys[n] for n in names[j::40]} for j in range(40)]
        jobs = [(i, c, cn, ch) for i, c, cn in d2.CIPHERS for ch in chunks]
        rows = [r for part in pool.map(r304._work, jobs) for r in part]
    k1.report(label=f"#593 order-29 characters ({len(rows)} stream-sign-heads)", rows=rows, ctrl=max(ctrls))
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
