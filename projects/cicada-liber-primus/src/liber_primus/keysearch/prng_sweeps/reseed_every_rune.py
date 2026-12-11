"""Round #474: a generator reseeded at every rune, k_n the first output after srand(p_n), srand(φ(p_n)) or srand(n), so
the primes stay in the key with no hash. drand48's first draw from a small seed is near linear, so flatness is
shown.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.reseed_every_rune
"""

import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import search
from liber_primus.keysearch.prng_era_generators.java_php_generators import java, mt
from liber_primus.keysearch.prng_sweeps.seed_sweep_cost import drand, glibc
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N = lp.N
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))
GENERATORS = {
    "perl int(rand(29))": lambda s: drand(s, 1)[:, 0],
    "glibc rand() % 29": lambda s: glibc(s, 1)[:, 0],
    "java nextInt(29)": lambda s: [java(v, 1)[0] for v in s.tolist()],
    "mt19937 % 29": lambda s: [mt(v, 1, False)[0] % N for v in s.tolist()],
    "mt19937 scaled": lambda s: [mt(v, 1, False)[0] * N >> 32 for v in s.tolist()],
    "php5 mt_rand(0,28)": lambda s: [int(N * ((mt(v, 1, True)[0] >> 1) / 2147483648.0)) for v in s.tolist()],
    "python randrange(29)": lambda s: [random.Random(v).randrange(N) for v in s.tolist()],
    "python int(random()*29)": lambda s: [int(random.Random(v).random() * N) for v in s.tolist()],
}


def streams() -> dict[str, np.ndarray]:
    """Return the reseed-every-rune key streams for each generator and seed sequence."""
    seeds = {"p_n": P, "phi(p_n)": P - 1, "n": np.arange(1, len(P) + 1)}
    return {
        f"{g}, srand({s})": np.array(f(v.astype(np.int64)), dtype=np.int64)
        for g, f in GENERATORS.items()
        for s, v in seeds.items()
    }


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
    rng = np.random.default_rng(474)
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
    k1.report(label=f"#474 per-rune reseed ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
