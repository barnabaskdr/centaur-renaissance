"""Round #588: Blum–Micali orbits x <- g^x mod P on the next prime at or above each in-book integer of 10^6 to 2^64,
the five least primitive roots, seeds 3301, 1033 and 761, read as x mod 29 or floor(29x/P); #304's prefilter and
skip beam over offsets to 4,999 on the eight heads and their permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.blum_micali_orbits
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import primorial_keystream as r304

SEEDS, ROOTS, LO, HI = (3301, 1033, 761), 5, 10**6, 1 << 64
LENGTH = r304.OFFSETS + r304.NEED
MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)  # deterministic Miller–Rabin below 3.3 * 10^24


def is_prime(n: int) -> bool:
    """Return whether n is prime by Miller-Rabin with fixed bases."""
    if n < 2:
        return False
    for b in MR_BASES:
        if n % b == 0:
            return n == b
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for b in MR_BASES:
        x = pow(b, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def factors(n: int) -> set[int]:
    """Return the set of prime factors of n by trial division."""
    out, q = set(), 2
    while q * q <= n:
        while n % q == 0:
            out.add(q)
            n //= q
        q += 1 if q == 2 else 2
    return out | ({n} if n > 1 else set())


def roots(p: int) -> list[int]:
    """Return the ROOTS least primitive roots of the prime p."""
    fs, out, g = factors(p - 1), [], 2
    while len(out) < ROOTS:
        if all(pow(g, (p - 1) // f, p) != 1 for f in fs):
            out.append(g)
        g += 1
    return out


def primes() -> list[int]:
    """Return the next primes at or above each in-book integer in range."""
    out = set()
    for n in e2.seeds():
        if LO <= n < HI:
            while not is_prime(n):
                n += 1
            out.add(n)
    return sorted(out)


def streams() -> dict[str, np.ndarray]:
    """Return the orbit key streams for each prime, root, seed and reading."""
    out = {}
    for p in primes():
        for g in roots(p):
            for s in SEEDS:
                x, xs = s, []
                for _ in range(LENGTH):
                    x = pow(g, x, p)
                    xs.append(x)
                out[f"P {p} g {g} seed {s} mod 29"] = np.array([v % 29 for v in xs], dtype=np.int64)
                out[f"P {p} g {g} seed {s} scaled"] = np.array([29 * v // p for v in xs], dtype=np.int64)
    return out


def main() -> None:
    """Run ten planted controls, then (unless CONTROLS_ONLY) search the heads and copies."""
    t = time.time()
    keys = streams()
    print(f"python {sys.version.split()[0]}; primes {primes()}; streams {len(keys)}", flush=True)
    rng = np.random.default_rng(588)
    names = sorted(keys)
    runs = []
    for _ in range(10):
        name = names[int(rng.integers(len(names)))]
        off = int(rng.integers(0, r304.OFFSETS))
        plant = k1.encipher(plain=r304.PLAIN[3][: d2.HEAD], k=keys[name][off:], off=0)
        runs.append(r304.search(c=plant, keys={name: keys[name]}, model=r304.HELD)[f"{name}, sign +1"][0])
    print(f"controls {sorted(round(r, 3) for r in runs)}; found {sum(r >= d2.HIT for r in runs)} of 10", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [{n: keys[n] for n in names[j::4]} for j in range(4)]
    jobs = [(i, c, cn, ch) for i, c, cn in d2.CIPHERS for ch in chunks]
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = [r for part in pool.map(r304._work, jobs) for r in part]
    k1.report(label=f"#588 Blum–Micali ({len(rows)} stream-sign-heads)", rows=rows, ctrl=max(runs))
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
