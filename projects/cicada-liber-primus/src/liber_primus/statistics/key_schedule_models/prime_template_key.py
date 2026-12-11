"""Round #504: a prime template restarted and scaled in each word of 7 or more runes, k_j = t_w + a_w·g(j), g = p_j or
φ(p_j), t and a free per word, a 1 to 28. The test and null are #440's, with this key in place of the arithmetic
one.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.key_schedule_models.prime_template_key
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

LONG = np.array(lp.primes(80), dtype=np.int64)
TEMPLATES = {"p_j": LONG % N, "phi(p_j)": (LONG - 1) % N}


@njit(cache=True)
def scores(c, starts, g, lt, lu):
    """Per word and scale a, the best per-rune score over the 29 shifts t."""
    out = np.zeros((len(starts) - 1, N - 1))
    for w in range(len(starts) - 1):
        s, n = starts[w], starts[w + 1] - starts[w]
        for a in range(1, N):
            best = -1e18
            for t in range(N):
                x, y, v = -1, -1, 0.0
                for j in range(n):
                    q = (c[s + j] - t - a * g[j]) % N
                    v += lt[x, y, q] if x >= 0 else lu[q]
                    x, y = y, q
                best = max(best, v)
            out[w, a - 1] = best / n
    return out


def encipher(words: list[list[int]], *, g: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
    """Plants at the skip rate: a would-be doublet takes the next template entry."""
    out, last = [], -1
    for w in words:
        t, a, j, c = int(rng.integers(0, N)), int(rng.integers(1, N)), 0, []
        for p in w:
            q = (p + t + a * int(g[j])) % N
            j += 1
            while q == last and rng.random() < SKIP:
                q = (p + t + a * int(g[j])) % N
                j += 1
            c.append(q)
            last = q
        out.append(c)
    return out


def zscores(c: np.ndarray, *, starts: np.ndarray, g: np.ndarray, groups: dict, copies: int, seed: int) -> dict:
    """Return per-group z of the prime-template scores against within-word shuffled nulls."""
    real = scores(c, starts, g, d2.MODEL.lt, d2.MODEL.lu)
    null = [scores(shuffled(c, starts, seed + n), starts, g, d2.MODEL.lt, d2.MODEL.lu) for n in range(copies)]
    out = {}
    for name, grp in groups.items():
        r, nl = stats(real[grp]), np.array([stats(a[grp]) for a in null])
        z = (np.array(r) - nl.mean(axis=0)) / nl.std(axis=0)
        out[name] = (
            round(float(z[0]), 2),
            round(float(z[1]), 2),
            bool(r[0] > nl[:, 0].max()),
            bool(r[1] > nl[:, 1].max()),
        )
    return out


def main() -> None:
    """Score the words of 7 or more runes under the prime-template key against shuffled copies."""
    segs = lp.segments()
    pairs = [(i, w) for i in lp.UNSOLVED for w in segs[i][0] if len(w) >= MIN]
    words, group = [w for _, w in pairs], np.array([i for i, _ in pairs])
    print(f"python {sys.version.split()[0]}; words {len(words)}; longest {max(map(len, words))}", flush=True)
    text = [runes(w) for b in PROSE for w in tokens((lp.RAW / "gutenberg" / f"{b}.txt").read_text(encoding="utf-8"))[0]]
    text = [w for w in text if len(w) >= MIN]
    rng = np.random.default_rng(504)
    for name, g in TEMPLATES.items():
        for size in (len(words), int(np.bincount(group).max()), 60):
            runs = []
            for _ in range(PLANTS):
                s = int(rng.integers(0, len(text) - size))
                c, starts = flat(encipher(text[s : s + size], g=g, rng=rng))
                runs.append(
                    zscores(
                        c,
                        starts=starts,
                        g=g,
                        groups={"all": np.arange(size)},
                        copies=200,
                        seed=int(rng.integers(1 << 30)),
                    )["all"]
                )
            print(f"plants {name}, {size} words: {sorted(r[0] for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    c, starts = flat(words)
    groups = {"all": np.arange(len(words))} | {str(i): np.flatnonzero(group == i) for i in np.unique(group)}
    for name, g in TEMPLATES.items():
        for seg, row in zscores(c, starts=starts, g=g, groups=groups, copies=COPIES, seed=504).items():
            print(
                f"#504 {name} {seg}: z best scale per word {row[0]}, z one scale {row[1]}, above all {row[2:]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
