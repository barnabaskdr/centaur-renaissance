"""Round #370: p(S), φ(p(S)) and φ(S) mod 29 for S the solved words' Gematria sums or running sums in book order,
wrapped once, as a running key through #304's prefilter and skip beam on the eight heads and copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.prime_of_word_sums
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prime_digit_expansions.solved_word_sum_digits import SUMS
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, _work, search


def primes(limit: int) -> np.ndarray:
    """Return the primes below limit by sieve as an array."""
    s = np.ones(limit, dtype=bool)
    s[:2] = False
    for q in range(2, int(limit**0.5) + 1):
        if s[q]:
            s[q * q :: q] = False
    return np.flatnonzero(s)


def streams() -> dict[str, np.ndarray]:
    """Return the p(S), phi(p(S)) and phi(S) key streams for word sums and running sums."""
    run = list(itertools.accumulate(SUMS))
    p = primes(max(run) * 20)
    if not len(p) > max(run):
        raise ValueError("failed check: len(p) > max(run)")
    out = {}
    for name, xs in (("word sums", np.array(SUMS)), ("running word sums", np.array(run))):
        pr = p[xs - 1]
        phi = np.array([lp.phi(int(x)) for x in xs])
        for form, k in (("p(S)", pr % lp.N), ("phi(p(S))", (pr - 1) % lp.N), ("phi(S)", phi % lp.N)):
            out[f"{form}, {name}"] = np.concatenate([k, k[:300]]).astype(np.int64)
    return out


def main() -> None:
    """Run ten planted controls, then (unless CONTROLS_ONLY) search the heads and copies."""
    keys = streams()
    name = "phi(p(S)), word sums"
    rng = np.random.default_rng(370)
    runs = []
    for _ in range(10):
        s, o = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 500))
        plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=keys[name][o:], off=0)
        runs.append(search(c=plant, keys={name: keys[name]}, model=HELD)[f"{name}, sign +1"][0])
    ctrl = max(runs)
    print(f"controls {sorted(round(r, 3) for r in runs)}", flush=True)
    sizes = ", ".join(f"{k} {len(v)}" for k, v in keys.items())
    print(f"python {sys.version.split()[0]}; words {len(SUMS)}; {sizes}; control {ctrl:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#370 primes indexed by word sums, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
