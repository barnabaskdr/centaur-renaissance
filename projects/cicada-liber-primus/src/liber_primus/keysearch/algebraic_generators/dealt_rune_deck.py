"""Round #403: a key dealt from a deterministic deck of the 29 runes, Josephus count-outs and Faro shuffles, stepped by
the primes, phi(p), 3301 or 1033, through #304's skip search on the eight heads. Offsets cover every block offset.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.dealt_rune_deck
"""

import os
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, search

SIZE = OFFSETS + NEED + lp.N
P = [int(p) for p in lp.primes(2 * SIZE)]
STEPS = {"p_n": P, "phi(p_n)": [p - 1 for p in P], "3301": [3301] * (2 * SIZE), "1033": [1033] * (2 * SIZE)}


def josephus(steps: list[int], *, carry: bool) -> Iterator[int]:
    """Count round a circle, dealing each card reached; a finished deal restarts, or carries on in its dealt order."""
    deck, s = list(range(lp.N)), iter(steps)
    while True:
        circle, dealt, at = list(deck), [], 0
        while circle:
            at = (at + next(s) - 1) % len(circle)
            dealt.append(circle.pop(at))
        yield from dealt
        if carry:
            deck = dealt


def faro(steps: list[int], *, whole: bool) -> Iterator[int]:
    """Cut at the step and riffle, 15 cards on top if even, 14 if odd; deal the top card or the whole deck."""
    d = list(range(lp.N))
    for s in steps:
        c = s % lp.N
        d = d[c:] + d[:c]
        cut = 15 if s % 2 == 0 else 14
        top, bottom = d[:cut], d[cut:]
        d = [0] * lp.N
        d[::2], d[1::2] = (top, bottom) if cut == 15 else (bottom, top)
        yield from (d if whole else d[:1])


GENERATORS = {
    "josephus restart": lambda s: josephus(s, carry=False),
    "josephus carry": lambda s: josephus(s, carry=True),
    "faro top card": lambda s: faro(s, whole=False),
    "faro whole deck": lambda s: faro(s, whole=True),
}


def stream(gen, steps: list[int]) -> np.ndarray:
    """Return the first SIZE dealt values of a deck generator for a list of steps."""
    out = []
    for v in gen(steps):
        out.append(v)
        if len(out) == SIZE:
            break
    return np.array(out, dtype=np.int64)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the controls and the dealt-deck search on the heads and nulls."""
    ks = {f"{g} {s}": stream(f, st) for g, f in GENERATORS.items() for s, st in STEPS.items()}
    rng = np.random.default_rng(403)
    print(f"python {sys.version.split()[0]}; streams {len(ks)}", flush=True)
    for name, k in ks.items():
        print(f"   {name}: length {len(k)}, flat ioc {lp.ioc(k):.3f}, head {k[:12].tolist()}", flush=True)
    best = -99.0
    for g in GENERATORS:
        name, runs = f"{g} p_n", []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=ks[name][off:], off=0)
            runs.append(search(c=plant, keys={name: ks[name]}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {g}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#403 deck keys ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
