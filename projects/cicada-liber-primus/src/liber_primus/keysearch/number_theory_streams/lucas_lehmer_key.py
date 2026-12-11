"""Round #444: the Lucas-Lehmer recurrence s_(n+1) = s_n^2 - 2 mod M_q as a key, four seeds, reading each term's low or
top base-29 digit or all its digits, through #442's search. From seed 4 or 10 a Mersenne prime's terms reach 0 at n
= q - 2, then -2, then 2 for ever, so those low-digit streams hold q - 1 useful terms, then a Caesar shift.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.lucas_lehmer_key
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

EXPONENTS = (107, 127, 521, 607, 1279)
SEEDS = (4, 10, 3301, 1033)
READINGS = ("low digit", "top digit", "all digits, low first", "all digits, high first")


def digits(x: int, width: int) -> list[int]:
    """Return the low-first base-29 digits of x to a fixed width."""
    out = []
    for _ in range(width):
        x, r = divmod(x, lp.N)
        out.append(r)
    return out


def stream(q: int, seed: int, reading: str) -> np.ndarray:
    """Return the Lucas-Lehmer key stream for exponent q and seed under one digit reading."""
    m, s, out, width = (1 << q) - 1, seed, [], 0
    x = (1 << q) - 1
    while x:
        x //= lp.N
        width += 1
    while len(out) < SIZE:
        d = digits(s, width)
        out += {"low digit": d[:1], "top digit": d[-1:], "all digits, low first": d}.get(reading, d[::-1])
        s = (s * s - 2) % m
    return np.array(out[:SIZE], dtype=np.int64)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run planted controls on three streams, then search every head and report against the best."""
    ks = {f"M{q}, seed {s}, {r}": stream(q, s, r) for q in EXPONENTS for s in SEEDS for r in READINGS}
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    print(f"ioc {min(lp.ioc(k) for k in ks.values()):.3f} to {max(lp.ioc(k) for k in ks.values()):.3f}", flush=True)
    rng = np.random.default_rng(444)
    best = -99.0
    for name in ("M1279, seed 3301, low digit", "M521, seed 4, all digits, low first", "M607, seed 1033, top digit"):
        k, runs = ks[name], []
        print(f"{name}: ioc {lp.ioc(k):.3f}", flush=True)
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#444 Lucas–Lehmer stream ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
