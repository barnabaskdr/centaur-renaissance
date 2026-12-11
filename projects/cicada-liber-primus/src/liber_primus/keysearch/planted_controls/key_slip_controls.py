"""Round #510: one or two key slips inside a 200-rune head, jump or stall, against the shared search's reach. No real
text is searched. A head's offset is free, so only a slip inside it can hide the key.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.planted_controls.key_slip_controls
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

N, PLANTS, HIT = 29, 30, -4.5
DIVINITY = [23, 10, 1, 10, 9, 10, 16, 26]


def enciphered(plain: list[int], *, k: np.ndarray, off: int, slips: dict[int, int]) -> list[int]:
    """k1.encipher's skip rule, with the key pointer moved by slips[i] before rune i."""
    out, j = [], off
    for i, pr in enumerate(plain):
        j += slips.get(i, 0)
        c = (pr + int(k[j % len(k)])) % N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + int(k[j % len(k)])) % N
            j += 1
        out.append(c)
    return out


def _plant(item: tuple) -> tuple:
    name, k, n, move, seed = item
    rng = np.random.default_rng(seed)
    s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
    at = sorted(int(x) for x in rng.integers(1, d2.HEAD, size=n))
    c = enciphered(PLAIN[3][s : s + d2.HEAD], k=k, off=off, slips=dict.fromkeys(at, move))
    return name, n, move, at[0] if at else -1, search(c=c, keys={name: k}, model=HELD)[f"{name}, sign +1"][0]


def main() -> None:
    """Plant keyed controls with 0 to 2 slips and report the search's reach per slip count and key."""
    keys = {"phi": (P[:SIZE] - 1) % N, "p": P[:SIZE] % N, "DIVINITY": np.resize(np.array(DIVINITY), SIZE)}
    combos = [(a, k, n, m) for a, k in keys.items() for n in (0, 1, 2) for m in (1, -1)]
    jobs = [(*c, 510 + 1000 * j + i) for j, c in enumerate(combos) for i in range(PLANTS)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(_plant, jobs, chunksize=4))
    head = {}
    for n in (0, 1, 2):
        sel = [r for r in rows if r[1] == n]
        head[n] = float(np.mean([r[4] >= HIT for r in sel]))
        print(f"slips {n}: reach {head[n]:.3f} of {len(sel)}, best {max(r[4] for r in sel):.3f}", flush=True)
        for name in keys:
            part = [r for r in sel if r[0] == name]
            print(f"  {name}: {np.mean([r[4] >= HIT for r in part]):.3f}", flush=True)
    for third, (a, b) in enumerate(((0, 67), (67, 134), (134, 200))):
        sel = [r for r in rows if r[1] == 1 and a <= r[3] < b]
        print(f"one slip, third {third}: {np.mean([r[4] >= HIT for r in sel]):.3f} of {len(sel)}", flush=True)
    for move in (1, -1):
        sel = [r for r in rows if r[1] == 1 and r[2] == move]
        print(f"one slip, move {move:+d}: {np.mean([r[4] >= HIT for r in sel]):.3f}", flush=True)
    for lam in (1, 5, 20):
        clean = math.exp(-0.2 * lam)
        one = clean * head[0] + (1 - clean) * head[1]
        print(f"lambda {lam}: head reach {one:.3f}, any of eight {1 - (1 - one) ** 8:.4f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
