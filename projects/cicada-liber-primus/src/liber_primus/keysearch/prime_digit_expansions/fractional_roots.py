"""Round #464: k_n read from the fractional part of the j-th root of p_n, φ(p_n) or n, as SHA-2's constants are built.
Exact integer roots to 64 bits, read as the first or second base-29 digit, rounded, or a 32- or 64-bit word mod 29.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.fractional_roots
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N, BITS, POWERS = lp.N, 64, (2, 3, 4, 5)
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))
READINGS = {
    "digit 1": lambda f: (f * N) >> BITS,
    "digit 2": lambda f: ((f * N * N) >> BITS) % N,
    "rounded": lambda f: ((f * N + (1 << (BITS - 1))) >> BITS) % N,
    "word 32": lambda f: (f >> 32) % N,
    "word 64": lambda f: f % N,
}


def iroot(v: int, *, j: int) -> int:
    """Return the exact integer j-th root of v by Newton iteration."""
    x = 1 << ((v.bit_length() + j - 1) // j)
    while True:
        y = ((j - 1) * x + v // x ** (j - 1)) // j
        if y >= x:
            return x
        x = y


def streams() -> dict[str, np.ndarray]:
    """Return the fractional-root key streams for each sequence, root and reading."""
    ps = [int(p) for p in P[: SIZE + NEED]]
    base = {"p_n": ps, "phi(p_n)": [p - 1 for p in ps], "n": list(range(1, len(ps) + 1))}
    out = {}
    for name, b in base.items():
        for j in POWERS:
            frac = [iroot(x << (j * BITS), j=j) & ((1 << BITS) - 1) for x in b]
            for tag, read in READINGS.items():
                out[f"{name}^(1/{j}) {tag}"] = np.array([read(f) for f in frac], dtype=np.int64)
    return out


def cipher_ioc(k: np.ndarray) -> float:
    """Return the index of coincidence the key's distribution gives a solved-text cipher."""
    key = np.bincount(k, minlength=N) / len(k)
    c = np.array([SOLVED[(i - np.arange(N)) % N] @ key for i in range(N)])
    return float(N * c @ c)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, print their reach and range, then search the heads."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(464)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        r = sorted(round(x, 3) for x in runs)
        reach = sum(x >= -4.5 for x in r)
        print(f"controls {name}, cipher ioc {cipher_ioc(k):.4f}: {reach}, {r[0]}, {r[-1]}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#464 fractional parts of roots ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
