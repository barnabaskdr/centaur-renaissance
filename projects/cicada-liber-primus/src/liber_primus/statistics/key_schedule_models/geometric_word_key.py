"""Round #443: a key k_j = t_w·r_w^j in GF(29) inside each word of 7 or more runes, t and r free per word, r 2 to 28.
The test and null are #440's, with the geometric key in place of the arithmetic one.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.geometric_word_key
"""

import os
import sys

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.statistics.key_schedule_models.progressive_word_key import (
    COPIES,
    MIN,
    PLANTS,
    SKIP,
    N,
    flat,
    shuffled,
    stats,
)
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, tokens


@njit(cache=True)
def scores(c, starts, lt, lu):
    """Per word and ratio, the best per-rune score over the 29 multipliers t."""
    out = np.zeros((len(starts) - 1, N - 2))
    for w in range(len(starts) - 1):
        a, n = starts[w], starts[w + 1] - starts[w]
        for r in range(2, N):
            best = -1e18
            for t in range(N):
                x, y, v, k = -1, -1, 0.0, t
                for j in range(n):
                    q = (c[a + j] - k) % N
                    k = k * r % N
                    v += lt[x, y, q] if x >= 0 else lu[q]
                    x, y = y, q
                best = max(best, v)
            out[w, r - 2] = best / n
    return out


def encipher(words: list[list[int]], *, rng: np.random.Generator) -> list[list[int]]:
    """Plants at the skip rate: a would-be doublet takes the next power of r."""
    out, last = [], -1
    for w in words:
        t, r, c = int(rng.integers(1, N)), int(rng.integers(2, N)), []
        k = t
        for p in w:
            q = (p + k) % N
            k = k * r % N
            while q == last and rng.random() < SKIP:
                q = (p + k) % N
                k = k * r % N
            c.append(q)
            last = q
        out.append(c)
    return out


def zscores(c: np.ndarray, *, starts: np.ndarray, groups: dict[str, np.ndarray], copies: int, seed: int) -> dict:
    """Return per-group z of the geometric-key scores against within-word shuffled nulls."""
    real = scores(c, starts, d2.MODEL.lt, d2.MODEL.lu)
    null = [scores(shuffled(c, starts, seed + n), starts, d2.MODEL.lt, d2.MODEL.lu) for n in range(copies)]
    out = {}
    for name, g in groups.items():
        r, nl = stats(real[g]), np.array([stats(a[g]) for a in null])
        z = (np.array(r) - nl.mean(axis=0)) / nl.std(axis=0)
        out[name] = (
            round(float(z[0]), 2),
            round(float(z[1]), 2),
            bool(r[0] > nl[:, 0].max()),
            bool(r[1] > nl[:, 1].max()),
        )
    return out


def main() -> None:
    """Score the words of 7 or more runes under the geometric key against shuffled copies."""
    segs = lp.segments()
    pairs = [(i, w) for i in lp.UNSOLVED for w in segs[i][0] if len(w) >= MIN]
    words, group = [w for _, w in pairs], np.array([i for i, _ in pairs])
    print(f"python {sys.version.split()[0]}; words {len(words)}", flush=True)
    text = [runes(w) for b in PROSE for w in tokens((lp.RAW / "gutenberg" / f"{b}.txt").read_text(encoding="utf-8"))[0]]
    text = [w for w in text if len(w) >= MIN]
    rng = np.random.default_rng(443)
    for size in (len(words), int(np.bincount(group).max()), 60):
        runs = []
        for _ in range(PLANTS):
            s = int(rng.integers(0, len(text) - size))
            c, starts = flat(encipher(text[s : s + size], rng=rng))
            runs.append(
                zscores(c, starts=starts, groups={"all": np.arange(size)}, copies=200, seed=int(rng.integers(1 << 30)))[
                    "all"
                ]
            )
        print(f"plants {size} words: {sorted(r[0] for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    c, starts = flat(words)
    groups = {"all": np.arange(len(words))} | {str(i): np.flatnonzero(group == i) for i in np.unique(group)}
    for name, row in zscores(c, starts=starts, groups=groups, copies=COPIES, seed=443).items():
        print(
            f"#443 {name}: z best ratio per word {row[0]}, z one ratio {row[1]}, above all copies {row[2:]}", flush=True
        )


if __name__ == "__main__":
    main()
