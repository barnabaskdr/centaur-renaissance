"""Round #447: φ(p_g(n)) or p_g(n), g the Gray code n ^ (n >> 1) or n bit-reversed in blocks of 2^13 or 2^14, entered
at the segment's start, the unsolved text's or the book's, then offsets to 4,999, through #442's search.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.modular_orbit_keys.gray_code_index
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

LENGTH = 22_000


def primes() -> np.ndarray:
    """Return the primes below 400,000 from a sieve."""
    sieve = np.ones(400_000, dtype=bool)
    sieve[:2] = False
    for x in range(2, 633):
        if sieve[x]:
            sieve[x * x :: x] = False
    return np.flatnonzero(sieve)


def rev(n: int, bits: int) -> int:
    """Return n mod 2^bits with its bits reversed."""
    return int(f"{n % (1 << bits):0{bits}b}"[::-1], 2)


def streams() -> dict[str, np.ndarray]:
    """Return the φ(p) and p key streams mod 29 under the Gray and bit-reversed index maps."""
    P = primes()
    maps = {"Gray": [n ^ (n >> 1) for n in range(LENGTH)]}
    maps |= {f"reversed {b}": [rev(n, b) for n in range(LENGTH)] for b in (13, 14)}
    if not max(max(m) for m in maps.values()) < len(P):
        raise ValueError("failed check: max((max(m) for m in maps.values())) < len(P)")
    out = {}
    for name, m in maps.items():
        out[f"φ(p), {name}"] = (P[m] - 1) % lp.N
        out[f"p, {name}"] = P[m] % lp.N
    return out


def entries() -> dict[int, tuple[int, int]]:
    """Each head's rune position in the unsolved text and in the book."""
    segs = lp.segments()
    sizes = [sum(len(w) for w in s[0]) for s in segs]
    return {i: (sum(sizes[lp.UNSOLVED[0] : i]), sum(sizes[:i])) for i, _, _ in d2.CIPHERS}


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks, at = item
    full = {}
    for name, k in ks.items():
        for label, a in zip(("segment", "unsolved", "book"), (0, *at), strict=True):
            full[f"{name}, from {label}"] = k[a:]
    real, null = search(c=c, keys=full, model=d2.MODEL), search(c=cn, keys=full, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run planted controls per stream, then search every head and report against the best control."""
    ks = streams()
    at = entries()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; entries {at}", flush=True)
    print(f"key ioc {min(lp.ioc(k) for k in ks.values()):.3f} to {max(lp.ioc(k) for k in ks.values()):.3f}", flush=True)
    if not max(max(a) for a in at.values()) + 5400 < LENGTH:
        raise ValueError("failed check: LENGTH > max((max(a) for a in at.values())) + 5400")
    rng = np.random.default_rng(447)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks, at[i]) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#447 Gray-code and bit-reversed index ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
