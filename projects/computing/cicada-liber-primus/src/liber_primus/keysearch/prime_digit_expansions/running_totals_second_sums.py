"""Round #382: running totals of φ(p_n), p_n and φ(n) mod 29 at all 29 start values, and their second sums, as key
streams through #304's prefilter and skip beam on the eight heads and permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.running_totals_second_sums
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, _work, search
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

LENGTH = 6000


def totients(n: int) -> np.ndarray:
    """Return Euler's phi for 1..n by sieve."""
    phi = np.arange(n + 1)
    for q in range(2, n + 1):
        if phi[q] == q:
            phi[q::q] -= phi[q::q] // q
    return phi[1:]


def streams() -> dict[str, np.ndarray]:
    """Return the running-total and second-sum key streams at every start value."""
    base = keys()
    bases = {
        "phi(p_n)": np.asarray(base["phi(p_n)"], dtype=np.int64)[:LENGTH],
        "p_n": np.asarray(base["p_n"], dtype=np.int64)[:LENGTH],
        "phi(n)": totients(LENGTH) % lp.N,
    }
    out = {}
    for name, k in bases.items():
        once = np.cumsum(k) % lp.N
        for s in range(lp.N):
            out[f"sum {name} +{s}"] = (once + s) % lp.N
        out[f"second sum {name}"] = np.cumsum(once) % lp.N
    return out


def main() -> None:
    """Run ten planted controls, then (unless CONTROLS_ONLY) search the heads and copies."""
    keys_ = streams()
    rng = np.random.default_rng(382)
    name = "sum phi(p_n) +0"
    runs = []
    for _ in range(10):
        s, o = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, OFFSETS))
        plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=keys_[name][o:], off=0)
        runs.append(search(c=plant, keys={name: keys_[name]}, model=HELD)[f"{name}, sign +1"][0])
    print(
        f"python {sys.version.split()[0]}; streams {len(keys_)}; controls {sorted(round(r, 3) for r in runs)}",
        flush=True,
    )
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys_) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#382 integrated numeric keys, skip rule ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
