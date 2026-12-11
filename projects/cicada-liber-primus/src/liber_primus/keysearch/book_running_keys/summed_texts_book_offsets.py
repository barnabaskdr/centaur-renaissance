"""Round #586: three of #415's texts summed, each entering at its own book offset: 0, 761, 1033, 3301, the head's rune
position in the whole book, or its position from LP2's first unsolved segment. Skip beam on the eight heads and
their permuted nulls, both signs; a set whose offset runs past its text's end is skipped and counted.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.summed_texts_book_offsets
"""

import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_running_keys import summed_texts as r415
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

KLEN = 2 * d2.HEAD + 8
NUMBERS = (0, 761, 1033, 3301)


def texts() -> dict[str, np.ndarray]:
    """Return the #415 text rune streams by title."""
    names = set(r415.texts())
    return {n.removesuffix(" :: rune"): k for n, k in k1.text_streams().items() if n.removesuffix(" :: rune") in names}


def offsets() -> dict[int, list[int]]:
    """Return the candidate book offsets for each head."""
    lens = [sum(len(w) for w in ws) for ws, _ in lp.segments()]
    first = min(lp.UNSOLVED)
    return {i: sorted({*NUMBERS, sum(lens[:i]), sum(lens[first:i])}) for i, _, _ in d2.CIPHERS}


def key(ks: dict[str, np.ndarray], names: tuple[str, ...], offs: tuple[int, ...]) -> np.ndarray | None:
    """Return the sum of three text windows at their offsets, or None when one runs past its text."""
    if any(o + KLEN > len(ks[n]) for n, o in zip(names, offs, strict=True)):
        return None
    return np.sum([ks[n][o : o + KLEN] for n, o in zip(names, offs, strict=True)], axis=0) % lp.N


def _work(item: tuple) -> tuple[list[tuple], int]:
    i, c, cn, triples, offs, ks = item
    rows, skipped = [], 0
    for names in triples:
        for oo in itertools.product(offs, repeat=3):
            k = key(ks=ks, names=names, offs=oo)
            if k is None:
                skipped += 1
                continue
            real, null = r415.search(c, k, d2.MODEL), r415.search(cn, k, d2.MODEL)
            rows.append(
                (real[0], null[0], " + ".join(f"{n[:14]}@{o}" for n, o in zip(names, oo, strict=True)), i, real[1])
            )
    return rows, skipped


def main() -> None:
    """Search every text triple and offset set on the heads and nulls, counting skipped sets."""
    t = time.time()
    ks = texts()
    offs = offsets()
    triples = list(itertools.combinations(sorted(ks), 3))
    print(f"python {sys.version.split()[0]}; texts {len(ks)}; triples {len(triples)}; offsets {offs}", flush=True)
    rng = np.random.default_rng(586)
    runs = []
    while len(runs) < 10:
        names = triples[int(rng.integers(len(triples)))]
        oo = tuple(int(rng.choice(offs[d2.CIPHERS[len(runs) % 8][0]])) for _ in range(3))
        k = key(ks=ks, names=names, offs=oo)
        if k is None:
            continue
        s = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
        plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k, off=0)
        runs.append(r415.search(plant, k, HELD)[0])
    print(f"controls {sorted(round(r, 3) for r in runs)}; found {sum(r >= d2.HIT for r in runs)} of 10", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    n = len(triples) // 4 + 1
    jobs = [(i, c, cn, triples[j : j + n], offs[i], ks) for i, c, cn in d2.CIPHERS for j in range(0, len(triples), n)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        parts = list(pool.map(_work, jobs))
    rows = [r for p, _ in parts for r in p]
    print(f"sets searched {len(rows)}; skipped past a text's end {sum(s for _, s in parts)}", flush=True)
    k1.report(label=f"#586 texts at book offsets ({len(rows)} set-heads)", rows=rows, ctrl=max(runs))
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
