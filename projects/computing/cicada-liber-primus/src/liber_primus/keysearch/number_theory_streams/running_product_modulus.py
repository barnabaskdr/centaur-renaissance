"""Round #457: a running product under a book modulus as the key, Π φ(p_j), Π p_j or n! mod M, then mod 29. The product
sticks at zero once a factor shares M's prime; the stream stops there, followed by the zeros it would give.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.running_product_modulus
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

MODULI = (3301, 1033, 3301 * 1033)


def product(factors: list[int], m: int) -> np.ndarray:
    """Return the running product of the factors mod m, mod 29, followed by the zeros it would give."""
    out, x = [], 1
    for f in factors:
        x = x * f % m
        if x == 0:
            break
        out.append(x % lp.N)
    return np.r_[np.array(out, dtype=np.int64), np.zeros(NEED, dtype=np.int64)]


def streams() -> dict[str, np.ndarray]:
    """Return the running-product key streams for each factor sequence and book modulus."""
    ps = [int(p) for p in P]
    source = {"prod phi(p)": [p - 1 for p in ps], "prod p": ps, "n!": list(range(1, len(ps) + 1))}
    return {f"{name} mod {m}": product(f, m) for name, f in source.items() for m in MODULI}


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run planted controls per stream, then search every head and report against the best control."""
    ks = streams()
    rng = np.random.default_rng(457)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, max(1, len(k) - 2 * NEED)))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}, terms {len(k) - NEED}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#457 running products ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
