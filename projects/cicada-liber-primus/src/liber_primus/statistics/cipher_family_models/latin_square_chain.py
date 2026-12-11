"""Round #450: c_i = L[c_(i-1)][p_i + k_i], L any Latin square. Runes sharing the cell (c_(i-1), k_i) share one
permutation, so same-rune pairs among them run at plaintext rates whatever L is. A z over offsets, per segment and
on the unsolved text as one stream. A skip shifting the key breaks alignment.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.latin_square_chain
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.primorial_keystream import OFFSETS
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, tokens

N, SKIP, COPIES, PLANTS = lp.N, 0.81, 20, 10


@njit(cache=True)
def best_z(c, k, offsets):
    """Max over offsets of the z of same-rune pairs among runes of one cell, against 1/29 of the pairs."""
    n, best, at = len(c), -99.0, 0
    cell, count = np.zeros(N * N * N, np.int64), np.zeros(N * N, np.int64)
    for off in range(offsets):
        pairs, same = 0, 0
        for i in range(1, n):
            a = c[i - 1] * N + k[(off + i) % len(k)]
            pairs += count[a]
            same += cell[a * N + c[i]]
            count[a] += 1
            cell[a * N + c[i]] += 1
        for i in range(1, n):
            a = c[i - 1] * N + k[(off + i) % len(k)]
            count[a] = 0
            cell[a * N + c[i]] = 0
        e = pairs / N
        z = (same - e) / np.sqrt(e) if e > 0 else -99.0
        if z > best:
            best, at = z, off
    return best, at


def square(rng: np.random.Generator) -> np.ndarray:
    """A Latin square with shuffled rows, columns and symbols, isotopic to Z29; the test uses no property of L."""
    r, s, t = rng.permutation(N), rng.permutation(N), rng.permutation(N)
    return t[(r[:, None] + s[None, :]) % N]


def encipher(plain: list[int], *, k: np.ndarray, off: int, rng: np.random.Generator) -> np.ndarray:
    """Plants at the skip rate: a would-be doublet redraws its column and the key stands."""
    L, c = square(rng), [int(rng.integers(0, N))]
    for i, p in enumerate(plain, start=1):
        col = (p + int(k[(off + i) % len(k)])) % N
        r = int(L[c[-1], col])
        while r == c[-1] and rng.random() < SKIP:
            r = int(L[c[-1], int(rng.integers(0, N))])
        c.append(r)
    return np.array(c, dtype=np.int64)


def offsets_of(key: str) -> int:
    """Return the number of key offsets to scan for the key stream."""
    return OFFSETS if key in ("phi(p_n)", "p_n") else len(runes(key))


def _work(item: tuple) -> tuple:
    name, c, ks, seed = item
    rng = np.random.default_rng(seed)
    real = {key: best_z(c, k=k, offsets=offsets_of(key)) for key, k in ks.items()}
    key = max(real, key=lambda x: real[x][0])
    nulls = []
    for _ in range(COPIES):
        d = np.array(dshuffle(c, rng=rng), dtype=np.int64)
        nulls.append(max(best_z(d, k=k, offsets=offsets_of(x))[0] for x, k in ks.items()))
    return name, len(c), key, round(float(real[key][0]), 2), int(real[key][1]), round(max(nulls), 2)


def main() -> None:
    """Plant controls at four sizes, then scan the real segments and stream."""
    ks = keys()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}", flush=True)
    rng = np.random.default_rng(450)
    text = [
        r
        for b in PROSE[:2]
        for w in tokens((lp.RAW / "gutenberg" / f"{b}.txt").read_text(encoding="utf-8"))[0]
        for r in runes(w)
    ]
    k = ks["phi(p_n)"]
    for size in (729, 1145, 3316, 12900):
        runs = []
        for _ in range(PLANTS):
            s, off = int(rng.integers(0, len(text) - size)), int(rng.integers(0, 4000))
            runs.append(float(best_z(encipher(text[s : s + size], k=k, off=off, rng=rng), k=k, offsets=4001)[0]))
        print(f"plants {size}: {sorted(round(r, 1) for r in runs)}", flush=True)
    flat = rng.integers(0, N, 3316).astype(np.int64)
    print(f"flat 3,316 runes, best z over offsets: {best_z(flat, k=k, offsets=OFFSETS)[0]:.2f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    segs = {str(i): np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i, _, _ in d2.CIPHERS}
    segs["all"] = np.concatenate(
        [np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i in lp.UNSOLVED]
    )
    with ProcessPoolExecutor(max_workers=8) as pool:
        for row in pool.map(_work, [(n, c, ks, 450 + j) for j, (n, c) in enumerate(segs.items())]):
            print(
                f"#450 {row[0]} ({row[1]}): best z {row[3]} ({row[2]}, offset {row[4]}), copies' max {row[5]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
