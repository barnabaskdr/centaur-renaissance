"""Round #526: a key grown from the solved text by self-encipherment, T_(r+1) = T_r + T_r rotated by s, mod 29, from
the solved plaintext in reading order, rounds 3 to 20 and shifts 1 to 60, tiled as the cyclic text it is, through
#442's skip search on the eight heads. A stream outside #456's expected cipher IoC band is marked and not searched.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.self_encipherment_growth
"""

import functools
import operator
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.prime_digit_expansions.concatenated_decimal_primes import cipher_ioc
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

N, BAND, CHUNK = 29, 1.0013, 20
ROUNDS, SHIFTS = range(3, 21), range(1, 61)


def streams() -> dict[str, np.ndarray]:
    """Return the self-enciphered key streams for every round and shift."""
    t0 = np.array(functools.reduce(operator.iadd, PLAIN, []), dtype=np.int64)
    out = {}
    for s in SHIFTS:
        t = t0.copy()
        for r in range(1, ROUNDS.stop):
            t = (t + np.roll(t, -s)) % N
            if r in ROUNDS:
                out[f"round {r} shift {s}"] = np.tile(t, SIZE // len(t) + 1)[:SIZE]
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Filter the streams by expected cipher IoC, then search the survivors on the heads and nulls."""
    every = streams()
    iocs = {k: cipher_ioc(v) for k, v in every.items()}
    ks = {k: v for k, v in every.items() if iocs[k] <= BAND}
    v = np.array(list(iocs.values()))
    print(f"streams {len(every)}; cipher ioc {v.min():.4f} to {v.max():.4f}; inside the band {len(ks)}", flush=True)
    for r in ROUNDS:
        out = [s for s in SHIFTS if iocs[f"round {r} shift {s}"] > BAND]
        print(f"round {r}: {len(out)} shifts outside the band", flush=True)
    rng, runs = np.random.default_rng(526), []
    names = list(ks)
    for _ in range(20):
        name = names[int(rng.integers(len(names)))]
        s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
        plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=ks[name][off:], off=0)
        runs.append(search(c=plant, keys={name: ks[name]}, model=HELD)[f"{name}, sign +1"][0])
    r = sorted(round(x, 3) for x in runs)
    print(f"controls: {sum(x >= k1.HIT for x in r)} of {len(r)} reach the line, {r[0]} to {r[-1]}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [dict(list(ks.items())[j : j + CHUNK]) for j in range(0, len(ks), CHUNK)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        items = [(i, c, cn, ch) for ch in chunks for i, c, cn in d2.CIPHERS]
        rows = [x for part in pool.map(_work, items) for x in part]
    k1.report(label=f"#526 self-grown solved-text keys ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    sys.exit(main())
