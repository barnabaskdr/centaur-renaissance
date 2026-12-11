"""Round #559: a linear congruential generator modulo a power of 29, x -> a x + c mod 29^k for k of 3 to 8, its top
base-29 digit as the key, with a, c and the seed from the book's numbers. #004.2's skip beam over offsets 0-31 on
the eight 200-rune heads. Stages: control, real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.power_of_modulus_lcg
"""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
NKEY = d2.OFFSETS + 2 * d2.HEAD + 8
BOOK = (1, 2, 3, 7, 11, 13, 17, 29, 167, 503, 509, 761, 1033, 3301)
KS = range(3, 9)


def lcg(a: int, c: int, seed: int, k: int, n: int) -> list[int]:
    """Return the top base-29 digits of a linear congruential generator mod 29^k."""
    m, x, out = N**k, seed % N**k, []
    for _ in range(n):
        x = (a * x + c) % m
        out.append(x // N ** (k - 1))
    return out


def params() -> list[tuple[int, int, int, int]]:
    """Return every a, c, seed and k combination drawn from the book numbers."""
    return [(a, c, s, k) for k in KS for a, c, s in product(BOOK, (0, *BOOK), BOOK)]


def work(p: tuple[int, int, int, int]) -> list[tuple]:
    """Search every head with the key of one parameter set and return the best scores."""
    a, c, s, k = p
    key = lcg(a, c, s, k, NKEY)
    out = []
    for i, ci, cn in d2.CIPHERS:
        sc, desc = d2.best_over(ci, k=key, model=d2.MODEL)
        scn, _ = d2.best_over(cn, k=key, model=d2.MODEL)
        out.append((sc, scn, f"a {a} c {c} seed {s} mod 29^{k}", i, desc))
    return out


def main() -> None:
    """Print the parameter-set count, run the control and, at the real stage, the search."""
    stage = os.environ["STAGE"]
    ps = params()
    sample = np.array(lcg(3301, 1033, 761, 6, 20000))
    print(f"parameter sets {len(ps)}; a 3301 c 1033 seed 761 mod 29^6 IoC {lp.ioc(sample):.4f}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for a, c, s, k in ((3301, 1033, 761, 6), (30, 1, 3301, 8)):
        key = lcg(a, c, s, k, NKEY)
        ci = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=np.array(key), off=13)
        sc, desc = d2.best_over(ci, k=key, model=held)
        print(f"control a {a} c {c} seed {s} mod 29^{k} at offset 13: {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}")
    if stage != "real":
        return
    rules_clean("559")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, ps, chunksize=16) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
