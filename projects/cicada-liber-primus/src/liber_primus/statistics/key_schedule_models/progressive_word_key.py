"""Round #440: a key k_j = t_w + j·s_w inside each word of 7 or more runes. Each word's trigram score, best shift, at
slopes 1 to 28; pooled as the mean of each word's best slope and as the best one slope for all words, whole text and
per segment, against runes shuffled within words. No stream is assumed, so a word's t and s are free.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.progressive_word_key
"""

import os
import sys

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.statistics.word_shape_texts.equal_sum_word_swap import PROSE, tokens

N, SKIP, MIN, COPIES, PLANTS = lp.N, 0.81, 7, 1000, 10


@njit(cache=True)
def scores(c, starts, lt, lu):
    """Per word and slope, the best per-rune score over the 29 shifts."""
    out = np.zeros((len(starts) - 1, N - 1))
    for w in range(len(starts) - 1):
        a, n = starts[w], starts[w + 1] - starts[w]
        for s in range(1, N):
            best = -1e18
            for t in range(N):
                x, y, v = -1, -1, 0.0
                for j in range(n):
                    r = (c[a + j] - t - j * s) % N
                    v += lt[x, y, r] if x >= 0 else lu[r]
                    x, y = y, r
                best = max(best, v)
            out[w, s - 1] = best / n
    return out


@njit(cache=True)
def shuffled(c, starts, seed):
    """Shuffle the runes within each word."""
    np.random.seed(seed)
    out = c.copy()
    for w in range(len(starts) - 1):
        out[starts[w] : starts[w + 1]] = np.random.permutation(out[starts[w] : starts[w + 1]])
    return out


def stats(a: np.ndarray) -> tuple[float, float]:
    """Return the mean of each word best slope and the best single slope for all words."""
    return float(a.max(axis=1).mean()), float(a.mean(axis=0).max())


def flat(words: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Flatten words into one rune array with word start offsets."""
    return np.array([r for w in words for r in w], dtype=np.int64), np.r_[0, np.cumsum([len(w) for w in words])]


def encipher(words: list[list[int]], *, rng: np.random.Generator) -> list[list[int]]:
    """Plants at the skip rate: a would-be doublet takes the next j."""
    out, last = [], -1
    for w in words:
        t, s, j, c = int(rng.integers(0, N)), int(rng.integers(1, N)), 0, []
        for p in w:
            r = (p + t + j * s) % N
            j += 1
            while r == last and rng.random() < SKIP:
                r = (p + t + j * s) % N
                j += 1
            c.append(r)
            last = r
        out.append(c)
    return out


def zscores(c: np.ndarray, *, starts: np.ndarray, groups: dict[str, np.ndarray], copies: int, seed: int) -> dict:
    """Real statistics and, per group, their z and the copies' maxima."""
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
    """Score the words of 7 or more runes whole, per segment and against within-word shuffles."""
    segs = lp.segments()
    words, group = [], []
    for i in lp.UNSOLVED:
        for w in segs[i][0]:
            if len(w) >= MIN:
                words.append(w)
                group.append(i)
    group = np.array(group)
    print(
        f"python {sys.version.split()[0]}; words {len(words)}; by segment {np.unique(group, return_counts=True)}",
        flush=True,
    )
    text = [runes(w) for b in PROSE for w in tokens((lp.RAW / "gutenberg" / f"{b}.txt").read_text(encoding="utf-8"))[0]]
    text = [w for w in text if len(w) >= MIN]
    rng = np.random.default_rng(440)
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
        print(f"plants {size} words: {sorted((r[0], r[1]) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    c, starts = flat(words)
    groups = {"all": np.arange(len(words))} | {str(i): np.flatnonzero(group == i) for i in np.unique(group)}
    for name, row in zscores(c, starts=starts, groups=groups, copies=COPIES, seed=440).items():
        print(
            f"#440 {name}: z best slope per word {row[0]}, z one slope {row[1]}, above all copies {row[2:]}", flush=True
        )


if __name__ == "__main__":
    main()
