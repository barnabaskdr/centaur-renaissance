"""Round #327: Rule 30's centre column from one live cell, as 5-bit groups (29–31 rejected), bytes mod 29 or bytes
under 232 mod 29, straight or inverted, through #304's prefilter and skip beam on the eight heads and copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.rule_thirty_column
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN, _work, search

STEPS = 60_000


def column() -> np.ndarray:
    """Return the centre column of Rule 30 grown from one live cell."""
    cells = np.zeros(2 * STEPS + 1, dtype=bool)
    cells[STEPS] = True
    out = np.zeros(STEPS, dtype=np.int64)
    for t in range(STEPS):
        out[t] = cells[STEPS]
        left, right = np.roll(cells, 1), np.roll(cells, -1)
        cells = left ^ (cells | right)
    return out


def groups(bits: np.ndarray, width: int) -> np.ndarray:
    """Return the integers read from consecutive bit groups of a given width."""
    n = len(bits) // width
    return bits[: n * width].reshape(n, width) @ (1 << np.arange(width - 1, -1, -1))


def streams(bits: np.ndarray) -> dict[str, np.ndarray]:
    """Return the key streams from the 5-bit and byte groupings, straight and inverted."""
    out = {}
    for name, b in (("straight", bits), ("inverted", 1 - bits)):
        g5, g8 = groups(bits=b, width=5), groups(bits=b, width=8)
        out[f"{name} 5-bit reject"] = g5[g5 < 29]
        out[f"{name} byte mod 29"] = g8 % lp.N
        out[f"{name} byte reject mod 29"] = g8[g8 < 232] % lp.N
    return out


def main() -> None:
    """Run the planted control and the Rule 30 search on the heads and copies."""
    bits = column()
    keys = streams(bits=bits)
    name = "straight 5-bit reject"
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=keys[name][1234:], off=0)
    ctrl = search(c=plant, keys={name: keys[name]}, model=HELD)[f"{name}, sign +1"][0]
    sizes = ", ".join(f"{k} {len(v)}" for k, v in keys.items())
    print(f"python {sys.version.split()[0]}; bits {bits[:16].tolist()}; {sizes}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, keys) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#327 Rule 30 centre column, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
