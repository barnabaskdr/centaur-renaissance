"""Round #462: a stream that enters mid-segment, after a preface under something else. Every segment cut into 200-rune
tiles, each read like a head by #442's search under #344's 11 streams, so any stream running 400 runes fills a tile.
Plants sit deep in a real segment, at a random entry, read by the same scan of that segment's tiles.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.mid_segment_tiles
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
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

DEPTH = 2000


def tiles(c: list[int]) -> list[tuple[int, list[int]]]:
    """Consecutive 200-rune tiles, plus one flush with the end."""
    ends = list(range(0, len(c) - d2.HEAD + 1, d2.HEAD))
    if ends[-1] != len(c) - d2.HEAD:
        ends.append(len(c) - d2.HEAD)
    return [(a, c[a : a + d2.HEAD]) for a in ends]


def plant(c: list[int], k: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Return the ciphertext with an enciphered solved text spliced in at a random deep entry."""
    keyed = k1.encipher(plain=PLAIN[3], k=k[int(rng.integers(0, 4000)) :], off=0)
    e = int(rng.integers(DEPTH, len(c) - len(keyed)))
    return c[:e] + keyed + c[e + len(keyed) :]


def _work(item: tuple) -> list[tuple]:
    i, a, c, seed, ks = item
    cn = dshuffle(np.array(c), rng=np.random.default_rng(seed))
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, f"{i} at {a}", real[k][1]) for k in real]


def _control(item: tuple) -> float:
    c, name, k = item
    return max(search(c=t, keys={name: k}, model=HELD)[f"{name}, sign +1"][0] for _, t in tiles(c))


def main() -> None:
    """Run planted controls per stream, then search every tile of every segment and report."""
    ks, segs, rng = keys(), lp.segments(), np.random.default_rng(462)
    flat = {i: [r for w in segs[i][0] for r in w] for i in lp.UNSOLVED if i != 10}
    best, host = -99.0, flat[15]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name, k in ks.items():
            runs = list(pool.map(_control, [(plant(host, k, rng), name, k) for _ in range(10)]))
            best = max(best, *runs)
            print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        jobs = [(i, a, t, int(rng.integers(1 << 30)), ks) for i, c in flat.items() for a, t in tiles(c)]
        print(f"tiles {len(jobs)}", flush=True)
        rows = [r for part in pool.map(_work, jobs) for r in part]
    k1.report(label=f"#462 tiles ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
