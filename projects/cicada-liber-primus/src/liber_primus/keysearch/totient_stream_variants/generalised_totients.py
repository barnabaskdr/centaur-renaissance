"""Round #454: generalised totients of primes as the key, ψ(p_n) = p_n + 1 and the Fermat quotients (a^(p_n - 1) -
1)/p_n for a = 2, 3301 and 1033, a term dividing a set to zero; read through #442's search.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.totient_stream_variants.generalised_totients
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
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P


def streams() -> dict[str, np.ndarray]:
    """Return the ψ and Fermat-quotient streams of the primes mod 29."""
    ps = [int(p) for p in P[:SIZE]]
    out = {"psi(p_n)": np.array([(p + 1) % lp.N for p in ps], dtype=np.int64)}
    for a in (2, 3301, 1033):
        q = [0 if a % p == 0 else (pow(a, p - 1, p * p) - 1) // p % lp.N for p in ps]
        out[f"fermat({a})"] = np.array(q, dtype=np.int64)
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant ten controls per stream, then search the heads and permuted copies for hits."""
    ks = streams()
    rng = np.random.default_rng(454)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}, ioc {lp.ioc(k):.3f}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#454 generalised totients ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
