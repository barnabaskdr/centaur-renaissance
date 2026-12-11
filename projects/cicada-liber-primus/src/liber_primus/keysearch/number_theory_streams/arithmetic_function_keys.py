"""Round #597: arithmetic functions of n as the key (Carmichael lambda, sigma, sopfr, each mod 29, scaled by 1 to 14),
and the primes written end to end in binary, read in 5-bit groups with values over 28 dropped, at bit phases 0 to 4;
#304's prefilter and skip beam to offsets 4,999 on the eight heads and permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.arithmetic_function_keys
"""

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines import primorial_keystream as r304

SCALES = range(1, 15)
LENGTH = r304.OFFSETS + r304.NEED


def factor(n: int) -> dict[int, int]:
    """Return n's prime factorisation as {prime: exponent}."""
    out: dict[int, int] = {}
    q = 2
    while q * q <= n:
        while n % q == 0:
            out[q] = out.get(q, 0) + 1
            n //= q
        q += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def carmichael(n: int) -> int:
    """Return lambda(n), the exponent of the multiplicative group mod n."""
    out = 1
    for p, e in factor(n).items():
        part = 2 ** (e - 2) if p == 2 and e >= 3 else p ** (e - 1) * (p - 1)
        out = out * part // math.gcd(out, part)
    return out


def sigma(n: int) -> int:
    """Return the sum of n's divisors."""
    return math.prod((p ** (e + 1) - 1) // (p - 1) for p, e in factor(n).items())


def sopfr(n: int) -> int:
    """Return the sum of n's prime factors with multiplicity."""
    return sum(p * e for p, e in factor(n).items())


def binary_primes(phase: int) -> np.ndarray:
    """Return 5-bit groups of the concatenated binary primes from bit `phase`, values over 28 dropped."""
    bits = "".join(format(int(p), "b") for p in lp.primes(4000))[phase:]
    groups = [int(bits[i : i + 5], 2) for i in range(0, len(bits) - 4, 5)]
    return np.array([g for g in groups if g < lp.N][:LENGTH], dtype=np.int64)


def streams() -> dict[str, np.ndarray]:
    """Return the scaled arithmetic-function keys and the binary-prime keys at each bit phase."""
    ns = range(1, LENGTH + 1)
    out = {}
    for name, f in (("lambda", carmichael), ("sigma", sigma), ("sopfr", sopfr)):
        base = np.array([f(n) % lp.N for n in ns], dtype=np.int64)
        for a in SCALES:
            out[f"{name} a {a}"] = a * base % lp.N
    for phase in range(5):
        out[f"binary primes phase {phase}"] = binary_primes(phase=phase)
    return out


def check(keys: dict[str, np.ndarray]) -> bool:
    """Return whether reference values hold and every stream has LENGTH values."""
    ref = carmichael(8) == 2 and carmichael(15) == 4 and carmichael(561) == 80 and carmichael(1) == 1
    ref &= sigma(12) == 28 and sigma(1) == 1 and sopfr(12) == 7 and sopfr(1) == 0
    ref &= "".join(format(int(p), "b") for p in lp.primes(5)).startswith("1011101111")
    return bool(ref and all(len(k) == LENGTH for k in keys.values()))


def _plant(item: tuple[str, np.ndarray, int]) -> float:
    name, k, off = item
    plant = k1.encipher(plain=r304.PLAIN[3][: d2.HEAD], k=k[off:], off=0)
    res = r304.search(c=plant, keys={name: k}, model=r304.HELD)
    return max(v[0] for v in res.values())


def main() -> None:
    """Plant ten controls, then search every stream on every head in chunks and report."""
    t = time.time()
    keys = streams()
    print(f"python {sys.version.split()[0]}; streams {len(keys)}; check {check(keys=keys)}", flush=True)
    rng = np.random.default_rng(597)
    names = sorted(keys)
    plants = [(n, keys[n], int(rng.integers(0, r304.OFFSETS))) for n in rng.choice(names, 10, replace=False)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        ctrls = list(pool.map(_plant, plants))
        print(f"controls {[round(c, 3) for c in ctrls]}; found {sum(c >= d2.HIT for c in ctrls)} of 10", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        chunks = [{n: keys[n] for n in names[j::20]} for j in range(20)]
        jobs = [(i, c, cn, ch) for i, c, cn in d2.CIPHERS for ch in chunks]
        rows = [r for part in pool.map(r304._work, jobs) for r in part]
    label = f"#597 arithmetic-function and binary-prime keys ({len(rows)} stream-sign-heads)"
    k1.report(label=label, rows=rows, ctrl=max(ctrls))
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
