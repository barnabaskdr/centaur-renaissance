"""Round #591: the seeded keys of #324, #333, #355, #524 and #576, rebuilt by each round's own keys(), through the skip
beam on every key with no prefilter, both signs, on the eight heads and their permuted copies; two plants per round.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.seeded_keys_full_beam
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.prng_era_generators import java_php_generators as r333
from liber_primus.keysearch.prng_era_generators import language_runtime_generators as r524
from liber_primus.keysearch.prng_era_generators import mathematica_seed_random as r576
from liber_primus.keysearch.prng_era_generators import python_seed_streams as r324
from liber_primus.keysearch.prng_era_generators import ruby_random_streams as r355
from liber_primus.keysearch.prng_era_generators.phrase_seeded_generators import search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

ROUNDS = {"#324": r324.keys, "#333": r333.keys, "#355": r355.keys, "#524": r524.keys, "#576": r576.keys}
CHUNK = 2000


def _beam(item: tuple[str, int, list[int], list[int], list[str], np.ndarray]) -> tuple[str, int, tuple, tuple]:
    src, i, c, cn, names, ks = item
    return src, i, search(c=c, names=names, ks=ks, model=d2.MODEL), search(c=cn, names=names, ks=ks, model=d2.MODEL)


def _plant(item: tuple[str, list[str], np.ndarray, int]) -> tuple[str, float]:
    src, names, ks, j = item
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=ks[j], off=0)
    return src, search(c=plant, names=names, ks=ks, model=HELD)[0]


def main() -> None:
    """Rebuild every round's keys, run two plants per round, then beam-search all keys on the heads."""
    t = time.time()
    built = {src: fn() for src, fn in ROUNDS.items()}
    print(f"python {sys.version.split()[0]}; keys { {s: len(n) for s, (n, _) in built.items()} }", flush=True)
    rng = np.random.default_rng(591)
    plants = [(s, n, ks, int(j)) for s, (n, ks) in built.items() for j in rng.choice(len(n), size=2, replace=False)]
    jobs = [
        (s, i, list(c), list(cn), n[a : a + CHUNK], ks[a : a + CHUNK])
        for s, (n, ks) in built.items()
        for i, c, cn in d2.CIPHERS
        for a in range(0, len(n), CHUNK)
    ]
    with ProcessPoolExecutor(max_workers=10) as pool:
        ctrls = list(pool.map(_plant, plants))
        print(f"controls {[(s, round(v, 3)) for s, v in ctrls]}; found {sum(v >= d2.HIT for _, v in ctrls)} of 10")
        parts = list(pool.map(_beam, jobs))
    for src in ROUNDS:
        rows = []
        for i, _, _ in d2.CIPHERS:
            mine = [(r, n) for s, h, r, n in parts if s == src and h == i]
            real, null = max((r for r, _ in mine), key=lambda x: x[0]), max(n[0] for _, n in mine)
            rows.append((real[0], null, src, i, real[1]))
        ctrl = max(v for s, v in ctrls if s == src)
        k1.report(label=f"#591 {src} keys in full ({len(built[src][0])} keys)", rows=rows, ctrl=ctrl)
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
