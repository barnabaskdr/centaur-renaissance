"""Round #553: the Pollard-rho map x -> x^2 + c mod N on 3301's two RSA moduli and 3301 x 1033, c of 1, 2, 3, -1, -2,
3301 and 1033, seeds 2, 3, 3301 and 1033, read four ways as #405 read Blum-Blum-Shub (c = 0). #304's skip search on
the eight heads under the shared D rule. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.pollard_rho_map
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.rsa_keystreams.rsa_modulus_keys import moduli
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, search
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

SEEDS, CS, SIZE = (2, 3, 3301, 1033), (1, 2, 3, -1, -2, 3301, 1033), OFFSETS + NEED


def states(seed: int, c: int, n: int, count: int) -> list[int]:
    """Return count successive iterations of x -> x^2 + c modulo n."""
    out, x = [], seed
    for _ in range(count):
        x = (x * x + c) % n
        out.append(x)
    return out


def rho(seed: int, c: int, n: int) -> int:
    """Tail plus cycle length, by Brent's method; a short stream is already excluded by the comb."""
    power = lam = 1
    tortoise, hare = seed, (seed * seed + c) % n
    while tortoise != hare:
        if power == lam:
            tortoise, power, lam = hare, power * 2, 0
        hare, lam = (hare * hare + c) % n, lam + 1
    mu, t, h = 0, seed, seed
    for _ in range(lam):
        h = (h * h + c) % n
    while t != h:
        t, h, mu = (t * t + c) % n, (h * h + c) % n, mu + 1
    return mu + lam


def forms(seed: int, c: int, n: int) -> dict[str, np.ndarray]:
    """Return the four readings of the state sequence as key streams."""
    xs = states(seed, c, n, 5 * SIZE)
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
    """Run the STAGE (control or real) over every modulus, seed and constant."""
    stage = os.environ["STAGE"]
    ms = moduli() | {"3301 x 1033": 3301 * 1033}
    short = {f"seed {s} c {c}": rho(s, c, 3301 * 1033) for s in SEEDS for c in CS}
    print(f"python {sys.version.split()[0]}; rho length mod 3301 x 1033: {short}", flush=True)
    ks = {
        f"{m} seed {s} c {c} {f}": k
        for m, n in ms.items()
        for s in SEEDS
        for c in CS
        for f, k in forms(s, c, n).items()
    }
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(553)
    best = -99.0
    name0 = next(iter(ms))
    for f in ("x mod 29", "low 5 bits mod 29", "low byte mod 29", "5 parity bits mod 29"):
        name, runs = f"{name0} seed 2 c 1 {f}", []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=ks[name][off:], off=0)
            runs.append(search(c=plant, keys={name: ks[name]}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {f}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if stage != "real":
        return
    rules_clean("553")
    t = time.time()
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [
            r
            for part in pool.map(
                _work,
                [(i, c, cn, {k: v for k, v in ks.items() if k.startswith(m)}) for i, c, cn in d2.CIPHERS for m in ms],
            )
            for r in part
        ]
    k1.report(label=f"#553 Pollard rho ({len(rows)} searches)", rows=rows, ctrl=best)
    print(f"seconds {time.time() - t:.0f}")


if __name__ == "__main__":
    main()
