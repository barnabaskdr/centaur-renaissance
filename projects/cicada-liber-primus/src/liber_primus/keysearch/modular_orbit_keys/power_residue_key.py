"""Round #251: k_i = (g^i mod M) mod 29 for M = 3301 and 1033 and every base g, one period plus a margin so every start
is an offset, and Blum-Blum-Shub mod 3301 * 1033 from the book's seed integers; #008.2's stream search on the heads
beside permuted copies, in parts, with three planted controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.modular_orbit_keys.power_residue_key
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

MODULI, BBS_N, BBS_LEN = (3301, 1033), 3301 * 1033, 5_000
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def power(g: int, m: int) -> np.ndarray:
    """Return the powers of g modulo m, mod 29, for one period plus a margin."""
    out, x = [], 1
    for _ in range(m + 300):
        out.append(x % lp.N)
        x = x * g % m
    return np.array(out, dtype=np.int64)


def bbs(seed: int) -> np.ndarray:
    """Return the Blum-Blum-Shub stream mod 29 from a seed."""
    out, x = [], seed % BBS_N
    for _ in range(BBS_LEN):
        x = x * x % BBS_N
        out.append(x % lp.N)
    return np.array(out, dtype=np.int64)


def keys() -> list[tuple[str, int, int]]:
    """List every power-residue key (modulus, base) and every Blum-Blum-Shub seed key."""
    out = [("power", m, g) for m in MODULI for g in range(2, m - 1)]
    return out + [("bbs", 0, s) for s in k1.SEED_INTS]


def stream(key: tuple[str, int, int]) -> np.ndarray:
    """Return the key stream for one power-residue or Blum-Blum-Shub key."""
    kind, m, g = key
    return power(g=g, m=m) if kind == "power" else bbs(seed=g)


def _work(key: tuple[str, int, int]) -> list[tuple]:
    k = stream(key=key)
    name = f"{key[2]}^i mod {key[1]}" if key[0] == "power" else f"BBS from {key[2]}"
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c=c, k=k, model=d2.MODEL)
        null, _ = e4.search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, name, i, desc))
    return rows


def main() -> None:
    """Check the three planted controls, then search this GROUP_PART slice of the keys and report."""
    p = PLAIN[3][: d2.HEAD]
    ctrl = {}
    for key, off in ((("power", 3301, 2), 1234), (("power", 1033, 5), 77), (("bbs", 0, 3301), 500)):
        k = stream(key=key)
        ctrl[key] = e4.search(c=k1.encipher(plain=p, k=k, off=off), k=k, model=HELD)[0]
    print(f"python {sys.version.split()[0]}; keys {len(keys())}; controls {ctrl}", flush=True)
    passed = all(v >= k1.HIT for v in ctrl.values())
    # GROUP_PART i/n runs every nth key from i, for parts under 30 minutes
    i, n = map(int, os.environ.get("GROUP_PART", "0/1").split("/"))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, keys()[i::n], chunksize=16) for r in rs]
    k1.report(
        label=f"#251 group keystreams, part {i}/{n} ({len(rows)} searches)", rows=rows, ctrl=k1.HIT if passed else -99.0
    )


if __name__ == "__main__":
    main()
