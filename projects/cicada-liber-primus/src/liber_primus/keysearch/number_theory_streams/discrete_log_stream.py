"""Round #477: a discrete-log stream, the index of n, p_n or φ(p_n) to a primitive root of 3301 or 1033, reduced mod
29. The inverse of g^i: flat in residues, with period φ(m), 3,300 or 1,032. A multiple of m has no index and reads
0.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.discrete_log_stream
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N, MODULI, ROOTS = lp.N, (3301, 1033), 3
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))


def roots(m: int) -> list[int]:
    """Return the first primitive roots of the prime modulus m."""
    fs = [q for q in range(2, m) if (m - 1) % q == 0 and all(q % r for r in range(2, q))]
    good = (g for g in range(2, m) if all(pow(g, (m - 1) // q, m) != 1 for q in fs))
    return [next(good) for _ in range(ROOTS)]


def streams() -> dict[str, np.ndarray]:
    """Return the discrete-log streams of n, p_n and φ(p_n) to each root and modulus, mod 29."""
    seqs = {"n": np.arange(1, len(P) + 1), "p_n": P, "phi(p_n)": P - 1}
    out = {}
    for m in MODULI:
        for g in roots(m):
            ind, x = np.zeros(m, dtype=np.int64), 1
            for e in range(m - 1):
                ind[x], x = e, x * g % m
            for name, seq in seqs.items():
                out[f"ind_{g}({name}) mod {m}"] = ind[seq % m] % N
    return out


def cipher_ioc(k: np.ndarray) -> float:
    """Return the expected cipher index of coincidence of the key stream under the solved text."""
    key = np.bincount(k, minlength=N) / len(k)
    c = np.array([SOLVED[(i - np.arange(N)) % N] @ key for i in range(N)])
    return float(N * c @ c)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run planted controls per stream, then search every head and report against the best control."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(477)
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
    k1.report(label=f"#477 discrete-log stream ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
