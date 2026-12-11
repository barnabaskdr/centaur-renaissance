"""Round #430: coordinate addition beyond 5 x 6: digit-wise Z3^3 over 27 runes, F and one other held clear, and aett
coordinates 8 x 4 and 4 x 8; φ(p_n), p_n and the primers through a prefilter and a skip beam on the eight heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.extended_coordinate_addition
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

ZED = [("z3", x, op) for x in range(1, lp.N) for op in (1, -1)]
AETT = [("aett", s, op, e) for s, op, e in itertools.product(((4, 8), (8, 4)), (1, -1), ("advance", "wrap"))]
VARIANTS = ZED + AETT
WALKS, DEPTH, TOP, BEAM = ((10, 6, 1.0), (5, 16, 0.5)), 5, 16, 16


def triple(n: int) -> tuple[int, int, int]:
    """Return the three base-3 digits of a rune index."""
    return n // 9, n // 3 % 3, n % 3


@cache
def tables(v: tuple) -> tuple[np.ndarray, list, np.ndarray, frozenset]:
    """p x k -> c, -1 marking an empty cell that advances the key; held runes are written clear and keep the key."""
    e = np.zeros((lp.N, lp.N), dtype=np.int64)
    hold: frozenset = frozenset()
    if v[0] == "z3":
        hold = frozenset((0, v[1]))
        rest = [r for r in range(lp.N) if r not in hold]
        for p, k in itertools.product(range(lp.N), repeat=2):
            if p in hold:
                e[p, k] = p
            else:
                a, b = triple(rest.index(p)), triple(k % 27)
                t = [(x + v[2] * y) % 3 for x, y in zip(a, b, strict=True)]
                e[p, k] = rest[t[0] * 9 + t[1] * 3 + t[2]]
    else:
        r, c = v[1]
        for p, k in itertools.product(range(lp.N), repeat=2):
            y = (p // c + v[2] * (k // c)) % r * c + (p % c + v[2] * (k % c)) % c
            e[p, k] = y if y < lp.N else (-1 if v[3] == "advance" else 0)
    inv = [[[p for p in range(lp.N) if e[p, k] == c] for k in range(lp.N)] for c in range(lp.N)]
    pre = np.array([[(inv[c][k] or [0])[0] for k in range(lp.N)] for c in range(lp.N)])
    return e, inv, pre, hold


def decrypt(c: list[int], *, k: np.ndarray, tb: tuple, model: lp.NGram) -> tuple[float, list[int]]:
    """Decrypt by skip beam over a coordinate-addition table with held-clear runes."""
    out, inv, _, hold = tb
    beams = [(0.0, 0, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            shut = {-1, c[i - 1] if i else -1}
            kj = int(k[j % len(k)])
            opts = [(r, j + (r not in hold)) for r in inv[ci][kj]]
            for depth in range(1, DEPTH):
                kd = int(k[(j + depth) % len(k)])
                run = [int(k[(j + m) % len(k)]) for m in range(depth)]
                opts += [(q, j + depth + 1) for q in inv[ci][kd] if all(int(out[q, x]) in shut for x in run)]
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    if not beams:
        return -99.0, []
    return beams[0][0] / len(c), list(beams[0][2])


def starts(c: list[int], k: np.ndarray, pre: np.ndarray, model: lp.NGram, walk: tuple) -> np.ndarray:
    """Top offsets by a walk over chunks of runes that may slip 0-2 key places, as empties shift the key often."""
    step, chunks, slip = walk
    n, score, origin = len(k), np.zeros(OFFSETS), np.arange(OFFSETS)
    for m in range(chunks):
        idx = (np.arange(OFFSETS)[:, None] + m * step + np.arange(step)) % n
        gain = step * model.score_batch(pre[np.array(c[m * step : (m + 1) * step])[None, :], k[idx]])
        ways = np.stack([np.r_[np.full(s, -np.inf), score[: OFFSETS - s]] - s * slip for s in (0, 1, 2)])
        pick = ways.argmax(axis=0)
        origin = origin[np.maximum(np.arange(OFFSETS) - pick, 0)]
        score = gain + ways.max(axis=0)
    ranked = origin[np.argsort(-score)]
    return ranked[np.sort(np.unique(ranked, return_index=True)[1])[:TOP]]


def search(c: list[int], ks: dict[str, np.ndarray], v: tuple, model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Return the best score and decrypt per stream, prefiltered by start then beamed."""
    tb, out = tables(v), {}
    for name, k in ks.items():
        best = (-99.0, "")
        for j in sorted({int(x) for w in WALKS for x in starts(c, k, tb[2], model, w)}):
            sc, p = decrypt(c, k=k[int(j) :], tb=tb, model=model)
            if sc > best[0]:
                best = (sc, f"offset {int(j)} :: {lp.latin(p[:30])}")
        out[name] = best
    return out


def encipher(plain: list[int], *, k: np.ndarray, off: int, v: tuple, rng: np.random.Generator) -> list[int]:
    """Encipher by coordinate addition, holding the key still for clear runes."""
    out, _, _, hold = tables(v)
    c, j = [], off
    for x in plain:
        y = int(out[x, k[j]])
        j += x not in hold
        while x not in hold and (y == -1 or (c and y == c[-1] and rng.random() < 0.81)):
            y = int(out[x, k[j]])
            j += 1
        c.append(y)
    return c


def _work(item: tuple) -> list[tuple]:
    i, c, cn, v = item
    ks = keys()
    real, null = search(c, ks, v, d2.MODEL), search(cn, ks, v, d2.MODEL)
    return [(real[k][0], null[k][0], f"{v} {k}", i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted controls, then each coordinate variant on the heads and copies."""
    k = keys()["phi(p_n)"]
    rng = np.random.default_rng(430)
    print(f"python {sys.version.split()[0]}; variants {len(VARIANTS)}", flush=True)
    best = -99.0
    for v in (ZED[6], ZED[39], AETT[0], AETT[7]):
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = encipher(PLAIN[3][s : s + d2.HEAD], k=k, off=off, v=v, rng=rng)
            runs.append(search(plant, {"phi(p_n)": k}, v, HELD)["phi(p_n)"][0])
        best = max(best, *runs)
        print(f"controls {v}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    items = [(i, list(c), list(cn), v) for i, c, cn in d2.CIPHERS for v in VARIANTS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, items, chunksize=8) for r in part]
    k1.report(label=f"#430 coordinate addition ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
