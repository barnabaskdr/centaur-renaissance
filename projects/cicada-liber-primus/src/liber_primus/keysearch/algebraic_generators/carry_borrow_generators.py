"""Round #492: Marsaglia–Zaman generators mod 29, add-with-carry and subtract-with-borrow, on prime lag pairs. The
carry breaks GF(29) linearity, which #227 and #254 never had. Lag state is a primer repeated, or 3301 or 1033 in
base 29.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.carry_borrow_generators
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.prime_digit_expansions.concatenated_decimal_primes import cipher_ioc
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

N, LIMIT, CHUNK, WORKERS = lp.N, 64, 24, 8
LAGS = list(combinations([p for p in lp.primes(30) if p <= LIMIT], 2))
SEEDS = {w: runes(w) for w in k1.PRIMERS} | {"3301": [3, 26, 24], "1033": [1, 6, 18]}


def generate(state: list[int], *, r: int, s: int, add: bool) -> np.ndarray:
    """Generate an add-with-carry or subtract-with-borrow stream mod 29 from a seed state."""
    x = [state[i % len(state)] for i in range(s)]
    carry = 0
    for n in range(s, s + SIZE):
        t = x[n - s] + x[n - r] + carry if add else x[n - s] - x[n - r] - carry
        carry = int(t >= N if add else t < 0)
        x.append(t % N)
    return np.array(x[s:], dtype=np.int64)


def streams() -> dict[str, np.ndarray]:
    """Return every generator stream over the lag pairs, both forms and the seeds."""
    return {
        f"{'awc' if add else 'swb'} ({r},{s}) {name}": generate(state, r=r, s=s, add=add)
        for r, s in LAGS
        for add in (True, False)
        for name, state in SEEDS.items()
    }


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Print the cipher IoC range of every carry or borrow stream and the count above the threshold."""
    ks = streams()
    iocs = {name: cipher_ioc(k) for name, k in ks.items()}
    v = np.array(list(iocs.values()))
    print(
        f"streams {len(ks)}; cipher ioc {v.min():.4f} to {v.max():.4f}; above 1.0013 {(v > 1.0013).sum()}", flush=True
    )
    rng = np.random.default_rng(492)
    names = list(ks)
    best, reach = -99.0, 0
    for j, name in enumerate(rng.choice(names, 100, replace=False).tolist()):
        k = ks[name]
        s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
        plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
        sc = search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0]
        best, reach = max(best, sc), reach + (sc >= -4.5)
        print(f"control {j} {name}: {sc:.3f}", flush=True)
    print(f"controls reach {reach} of 100, best {best:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [dict(list(ks.items())[j : j + CHUNK]) for j in range(0, len(ks), CHUNK)]
    limit = int(os.environ.get("TIMING", 0)) or len(chunks)
    items = [(i, c, cn, part) for part in chunks[:limit] for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#492 carry generators ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
