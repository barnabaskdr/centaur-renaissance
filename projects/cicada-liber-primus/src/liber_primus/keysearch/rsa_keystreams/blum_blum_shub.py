"""Round #405: Blum-Blum-Shub, x -> x^2 mod N, on 3301's two RSA moduli, seeds 2, 3, 3301 and 1033, through #304's skip
search on the eight heads, four ways of reading a rune from the state.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.blum_blum_shub
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.rsa_keystreams.rsa_modulus_keys import moduli
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, search

SEEDS, SIZE = (2, 3, 3301, 1033), OFFSETS + NEED


def states(seed: int, n: int, count: int) -> list[int]:
    """Return count successive squarings of seed modulo n."""
    out, x = [], seed
    for _ in range(count):
        x = x * x % n
        out.append(x)
    return out


def forms(seed: int, n: int) -> dict[str, np.ndarray]:
    """Return the four readings of the state sequence as key streams."""
    xs = states(seed, n, 5 * SIZE)
    bits = np.array([x & 1 for x in xs], dtype=np.int64).reshape(-1, 5)
    return {
        "x mod 29": np.array([x % lp.N for x in xs[:SIZE]], dtype=np.int64),
        "low 5 bits mod 29": np.array([(x & 31) % lp.N for x in xs[:SIZE]], dtype=np.int64),
        "low byte mod 29": np.array([(x & 255) % lp.N for x in xs[:SIZE]], dtype=np.int64),
        "5 parity bits mod 29": (bits @ np.array([16, 8, 4, 2, 1])) % lp.N,
    }


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per reading, then search the heads and copies."""
    ms = moduli()
    ks = {f"{m} seed {s} {f}": k for m, n in ms.items() for s in SEEDS for f, k in forms(s, n).items()}
    print(f"python {sys.version.split()[0]}; streams {len(ks)}", flush=True)
    rng = np.random.default_rng(405)
    best = -99.0
    for f in ("x mod 29", "low 5 bits mod 29", "low byte mod 29", "5 parity bits mod 29"):
        name, runs = f"primary seed 3301 {f}", []
        print(f"{f}: ioc {lp.ioc(ks[name]):.3f}, head {ks[name][:10].tolist()}", flush=True)
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=ks[name][off:], off=0)
            runs.append(search(c=plant, keys={name: ks[name]}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {f}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#405 Blum-Blum-Shub ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
