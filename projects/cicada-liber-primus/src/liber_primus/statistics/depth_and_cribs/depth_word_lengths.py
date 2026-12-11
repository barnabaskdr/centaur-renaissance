"""Round #205: a plaintext stretch enciphered twice keeps its word lengths under both keys. Every pair of unsolved
segments, and each against itself at word offsets of 40 or more, is scanned on every diagonal for the best 40-word
window of equal lengths; the null reverses the second sequence.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.depth_and_cribs.depth_word_lengths
"""

import sys
import time
from itertools import combinations_with_replacement

import numpy as np

from liber_primus.core import gematria as lp

WINDOW, NEED, PLANTS, GATE, STRETCH, EDITS = 40, 36, 10, 9, 200, 3


def best(a: np.ndarray, b: np.ndarray, same: bool) -> tuple[int, int, int]:
    """Return the best window's equal count and its starts in a and b, over every diagonal b[i + d] against a[i]."""
    top = (0, -1, -1)
    for d in range(-(len(a) - WINDOW), len(b) - WINDOW + 1):
        if same and abs(d) < WINDOW:
            continue
        i0, i1 = max(0, -d), min(len(a), len(b) - d)
        w = np.convolve((a[i0:i1] == b[i0 + d : i1 + d]).astype(int), np.ones(WINDOW, int), "valid")
        j = int(w.argmax())
        if w[j] > top[0]:
            top = (int(w[j]), i0 + j, i0 + j + d)
    return top


def main() -> None:
    """Scan segment pairs on every diagonal for the best 40-word window of equal word lengths."""
    rng = np.random.default_rng(205)
    t = time.time()
    seqs = {i: np.array([len(w) for w in lp.segments()[i][0]]) for i in lp.UNSOLVED}
    seqs = {i: s for i, s in seqs.items() if len(s) >= WINDOW}
    print(f"python {sys.version.split()[0]}; segments and words { {i: len(s) for i, s in seqs.items()} }", flush=True)

    found = 0
    for j in range(PLANTS):
        a, b = rng.choice([i for i, s in seqs.items() if len(s) > STRETCH], size=2, replace=False)
        src, dst = seqs[int(a)], seqs[int(b)].copy()
        s, o = int(rng.integers(len(src) - STRETCH)), int(rng.integers(len(dst) - STRETCH))
        piece = src[s : s + STRETCH].copy()
        for e in rng.choice(STRETCH, size=EDITS, replace=False):
            piece[e] = rng.choice([v for v in range(1, 15) if v != piece[e]])
        dst[o : o + STRETCH] = piece
        score = best(a=src, b=dst, same=False)[0]
        found += score >= NEED
        print(f"   plant {j}: segment {a} into {b} at word {o}: best {score}/{WINDOW}")
    gate = found >= GATE
    print(f"control: {found} of {PLANTS}; gate {'passed' if gate else 'void'} ({time.time() - t:.0f} s)", flush=True)

    real, null = [], []
    for a, b in combinations_with_replacement(seqs, 2):
        r = best(a=seqs[a], b=seqs[b], same=a == b)
        n = best(a=seqs[a], b=seqs[b][::-1], same=False)
        real.append(r[0])
        null.append(n[0])
        print(f"   segments {a} and {b}: best {r[0]}/{WINDOW} at words {r[1]} and {r[2]}; reversed {n[0]}/{WINDOW}")
    hits = sum(r >= NEED and r > max(null) for r in real)
    print(
        f"real max {max(real)}/{WINDOW}, null max {max(null)}/{WINDOW}; hits {hits}; "
        f"{'HIT' if gate and hits else 'no hit'}; finished in {time.time() - t:.0f} s"
    )


if __name__ == "__main__":
    main()
