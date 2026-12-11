"""Round #384: the text as its own pointers: from every start each rune's index + 1, prime value or φ gives the next
place, forward or wrapped, per segment and whole, each walk scored by trigram z against shuffled copies of the
runes.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.text_as_pointers
"""

import os
import sys

import numpy as np
from numba import njit, prange

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

PV = np.array(lp.primes(lp.N), dtype=np.int64)
JUMPS = {"index + 1": np.arange(1, lp.N + 1, dtype=np.int64), "prime": PV, "phi(prime)": PV - 1}
MIN_WALK, COPIES = 60, 20


@njit(cache=False)
def walk(x, step, start, wrap, lt, mu, sd, seen):
    """Return a walk's trigram z, 0 if under MIN_WALK runes; a wrapped walk ends on its first return."""
    n = len(x)
    i, m, sc, a, b = np.int64(start), 0, 0.0, -1, -1
    tag = start + 1
    while True:
        if wrap:
            if seen[i] == tag:
                break
            seen[i] = tag
        elif i >= n:
            break
        r = x[i]
        if a >= 0:
            sc += lt[a, b, r]
            m += 1
        a, b = b, r
        i += step[r]
        if wrap:
            i %= n
    return (sc / m - mu) * np.sqrt(m) / sd if m >= 60 else 0.0


@njit(parallel=True, cache=False)
def scan(x, step, wrap, lt, mu, sd):
    """Score the pointer walk from every start of the stream by trigram z."""
    res = np.zeros(len(x))
    for s in prange(len(x)):
        res[s] = walk(x, step, s, wrap, lt, mu, sd, np.zeros(len(x), np.int64))
    return res


def forms(streams: dict[str, np.ndarray], lt: np.ndarray, mu: float, sd: float) -> list[tuple]:
    """Scan each stream under every jump rule, forward and wrapped, and return the results."""
    out = []
    for sn, x in streams.items():
        for jn, step in JUMPS.items():
            for wrap in (False, True):
                r = scan(x, step, wrap, lt, mu, sd)
                out.append((float(r.max()), f"{sn}, {jn}, {'wrapped' if wrap else 'forward'}, start {int(r.argmax())}"))
    return out


def plant(rng: np.random.Generator, n: int, message: list[int], step: np.ndarray) -> np.ndarray:
    """Build a random stream carrying a message laid along the pointer steps."""
    x = rng.integers(0, lp.N, n)
    i = 0
    for r in message:
        if i >= n:
            break
        x[i] = r
        i += step[r]
    return x


def main() -> None:
    """Scan the segments and the whole text against shuffled copies and the plants."""
    rng = np.random.default_rng(384)
    lt = np.asarray(HELD.lt, dtype=np.float64)
    mu, sd = float(lt.mean()), float(lt.std())
    segs = {f"segment {i}": np.array([r for w in lp.segments()[i][0] for r in w], dtype=np.int64) for i in lp.UNSOLVED}
    whole = {"whole text": np.concatenate(list(segs.values()))}
    print(f"python {sys.version.split()[0]}; uniform per-rune score {mu:.3f}, sd {sd:.3f}", flush=True)
    zs = []
    text = PLAIN[3]
    for _ in range(10):
        s = int(rng.integers(0, len(text) - 300))
        x = plant(rng, len(whole["whole text"]), text[s : s + 300], JUMPS["index + 1"])
        zs.append(round(float(scan(x, JUMPS["index + 1"], False, lt, mu, sd)[0]), 2))
    print(f"control, planted walk z (index + 1, forward, whole length): {sorted(zs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    all_ = whole | segs
    real = sorted(forms(all_, lt, mu, sd), reverse=True)
    nulls = []
    for _ in range(COPIES):
        copy = {k: rng.permutation(v) for k, v in all_.items()}
        nulls.append(max(r[0] for r in forms(copy, lt, mu, sd)))
    print(
        f"#384 forms {len(real)}; real max z {real[0][0]:.2f}; null maxima {sorted(round(n, 2) for n in nulls)}",
        flush=True,
    )
    for z, d in real[:5]:
        print(f"   z {z:.2f} {d}", flush=True)


if __name__ == "__main__":
    main()
