"""Round #472: primes or φ(p_n) written end to end in decimal, as Perl's string concatenation gives (Copeland–Erdős for
primes), read in groups of two or three digits at each phase, mod 29, whole or rejecting past the top multiple.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.concatenated_decimal_primes
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N, GROUPS = lp.N, (2, 3)
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))


def streams() -> dict[str, np.ndarray]:
    """Return the concatenated-digit key streams for each sequence, group size, phase and reduction."""
    ps = [int(p) for p in P]
    out = {}
    for name, seq in (("p_n", ps), ("phi(p_n)", [p - 1 for p in ps])):
        text = "".join(map(str, seq))
        for g, phase in ((size, f) for size in GROUPS for f in range(size)):
            vals = [int(text[j : j + g]) for j in range(phase, len(text) - g + 1, g)]
            top = 10**g // N * N
            out[f"{name} digits, groups {g} phase {phase}, mod"] = np.array(vals, dtype=np.int64)[: SIZE + NEED] % N
            kept = [v for v in vals if v < top]
            out[f"{name} digits, groups {g} phase {phase}, reject"] = np.array(kept, dtype=np.int64)[: SIZE + NEED] % N
    return out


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
    rng = np.random.default_rng(472)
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
    k1.report(label=f"#472 decimal concatenated primes ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
