"""Roadmap #015.15: Futura on page 56 suggests a Mac, so the BSD generators its libc gives: rand() and random(), seeded
by #006.2's in-book numbers (32 bits, as C would), mod 29 and scaled to 29. Each is compared with glibc's on 100
seeds. Decryption (skip-aware beam), the shared rule and the trials clause are as in #006.2.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.bsd_generators
"""

import ctypes
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators.era_prngs_book_seeds import CHECK, NKEY
from liber_primus.keysearch.prng_era_generators.era_prngs_book_seeds import seeds as numbers
from liber_primus.keysearch.prng_era_generators.ubuntu_libc_generators import glibc_rand
from liber_primus.keysearch.shared_engines.hash_derived_keys import CIPHERS, HEAD, HIT, MODEL, best_over, plain

LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
LIBC.random.restype = ctypes.c_long
M32 = 0xFFFFFFFF


def bsd_rand(seed: int, n: int) -> list[int]:
    """Return n draws of the libc rand() after srand(seed)."""
    LIBC.srand(ctypes.c_uint(seed & M32))
    return [LIBC.rand() for _ in range(n)]


def bsd_random(seed: int, n: int) -> list[int]:
    """Return n draws of the libc random() after srandom(seed)."""
    LIBC.srandom(ctypes.c_uint(seed & M32))
    return [LIBC.random() for _ in range(n)]


def keys(seed: int):
    """Yield the key lists the two BSD generators give a seed, mod 29 and scaled."""
    for name, f in (("bsd rand()", bsd_rand), ("bsd random()", bsd_random)):
        v = f(seed=seed, n=NKEY)
        yield f"{name} % 29", [x % 29 for x in v]
        yield f"{name} * 29 / 2^31", [x * 29 >> 31 for x in v]


def work(seed: int) -> list[tuple]:
    """Search every key form for a seed against each segment and its permuted copy."""
    out = []
    for name, k in keys(seed=seed):
        for i, c, cn in CIPHERS:
            sc, desc = best_over(c, k=k, model=MODEL)
            scn, _ = best_over(cn, k=k, model=MODEL)
            out.append((sc, scn, seed, name, i, desc))
    return out


def main() -> None:
    """Compare the generators with glibc, run a planted control, then search every seed."""
    same = {
        name: sum(f(seed=s, n=20) == glibc_rand(seed=s, n=20) for s in range(CHECK))
        for name, f in (("rand()", bsd_rand), ("random()", bsd_random))
    }
    sd = numbers()
    print(
        f"python {sys.version.split()[0]}; seeds {len(sd)}; segments {len(CIPHERS)}; seeds of {CHECK} equal to glibc: {same}"
    )
    ctrl_model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    k = dict(keys(seed=3301))["bsd random() % 29"]
    out, j = [], 5
    for pr in plain[3][:HEAD]:
        c = (pr + k[j]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + k[j]) % lp.N
            j += 1
        out.append(c)
    sc, desc = best_over(out, k=k, model=ctrl_model)
    print(f"control: segment 4 under srandom(3301) at offset 5 → {sc:.3f} ({desc[:22]}); hit: {sc >= HIT}")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, sd, chunksize=4) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"decryptions {len(rows)}: real max {real.max():.3f}, null max {null.max():.3f}; real hits "
        f"{int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; trials clause: {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) seed {r[2]!r} {r[3]} segment {r[4]} {r[5]}")


if __name__ == "__main__":
    main()
