"""Round #377: 3301's published number squares mod 29 as Hill matrices on n-rune blocks at every alignment, alone,
under an additive stream with the skip rule (c = H(p) + k), or over one (c = H(p + k)), on the eight heads and
copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.hill_number_squares
"""

import ast
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit, prange

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, TOP
from liber_primus.keysearch.shared_engines.primorial_keystream import search as stream_search
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

SOURCE = lp.RAW / "cicada_tools" / "secrets.py"
PREFIX, WIDTH = 30, 8
N = lp.N


def inverse(m: np.ndarray) -> np.ndarray | None:
    """Return the inverse of a matrix mod 29, or None if it is singular."""
    n = len(m)
    a = np.concatenate([m % N, np.eye(n, dtype=np.int64)], axis=1).astype(np.int64)
    for i in range(n):
        piv = next((r for r in range(i, n) if a[r, i]), None)
        if piv is None:
            return None
        a[[i, piv]] = a[[piv, i]]
        a[i] = a[i] * pow(int(a[i, i]), -1, N) % N
        for r in range(n):
            if r != i:
                a[r] = (a[r] - a[r, i] * a[i]) % N
    return a[:, n:]


def squares() -> dict[str, np.ndarray]:
    """Parse the Matrix literals of the local cicada_tools list, numbers only, and keep the invertible square ones."""
    out = {}
    for n, body in enumerate(re.findall(r"Matrix\(\s*(\[.*?\])\s*\)", SOURCE.read_text(encoding="utf-8"), re.S)):
        try:
            m = np.array(ast.literal_eval(body), dtype=np.int64)
        except ValueError, SyntaxError:
            continue
        if m.ndim == 2 and m.shape[0] == m.shape[1]:
            for name, x in ((f"square {n} ({len(m)}x{len(m)})", m), (f"square {n} transposed", m.T)):
                if inverse(x) is not None:
                    out[name] = x
    return out


@njit(cache=False)
def fixed(c, k, j0, sign, a, inv, lt, lu):
    """Score the first blocks with no skip, the prefilter's assumption."""
    n = len(inv)
    blocks = (len(c) - a) // n
    x, p = np.zeros(n, np.int64), np.zeros(n, np.int64)
    e, f, sc, count = -1, -1, 0.0, 0
    for b in range(blocks):
        for t in range(n):
            x[t] = (c[a + b * n + t] - sign * k[(j0 + b * n + t) % len(k)]) % N
        for r in range(n):
            s = 0
            for t in range(n):
                s += inv[r, t] * x[t]
            p[r] = s % N
            sc += lt[e, f, p[r]] if e >= 0 else lu[p[r]]
            e, f = f, p[r]
            count += 1
    return sc / max(count, 1)


@njit(parallel=True, cache=False)
def prescan(c, k, offsets, sign, a, inv, lt, lu):
    """Return the fixed-block beam score at each offset in parallel."""
    res = np.zeros(offsets)
    for j in prange(offsets):
        res[j] = fixed(c, k, j, sign, a, inv, lt, lu)
    return res


@njit(cache=False)
def beam(c, k, j0, sign, a0, inv, lt, lu, width):
    """A beam over blocks, each block trying every skip pattern consistent with the skip rule."""
    n, m = len(inv), len(k)
    blocks = (len(c) - a0) // n
    big = width * (1 << n)
    sc, jj, e, f = np.full(width, -1e18), np.full(width, j0), np.full(width, -1), np.full(width, -1)
    sc[0] = 0.0
    alive = 1
    cs, cj, ce, cf = np.zeros(big), np.zeros(big, np.int64), np.zeros(big, np.int64), np.zeros(big, np.int64)
    x = np.zeros(n, np.int64)
    for b in range(blocks):
        t = 0
        for s in range(alive):
            for mask in range(1 << n):
                j, good = jj[s], True
                for r in range(n):
                    i = a0 + b * n + r
                    if (mask >> r) & 1:
                        kn = k[(j + 1) % m]
                        y = (c[i] - sign * kn) % N
                        if i == 0 or (y + sign * k[j % m]) % N != c[i - 1]:
                            good = False
                            break
                        j += 2
                    else:
                        y = (c[i] - sign * k[j % m]) % N
                        j += 1
                    x[r] = y
                if not good:
                    continue
                score, u, v = sc[s], e[s], f[s]
                for r in range(n):
                    q = 0
                    for w in range(n):
                        q += inv[r, w] * x[w]
                    q %= N
                    score += lt[u, v, q] if u >= 0 else lu[q]
                    u, v = v, q
                cs[t], cj[t], ce[t], cf[t] = score, j, u, v
                t += 1
        keep = np.argsort(-cs[:t])[:width]
        alive = len(keep)
        for w in range(alive):
            q = keep[w]
            sc[w], jj[w], e[w], f[w] = cs[q], cj[q], ce[q], cf[q]
    return sc[0] / max(blocks * n, 1)


def over(c: np.ndarray, inv: np.ndarray, a: int) -> list[int]:
    """Undo the matrix first, for c = H(p + k), keeping whole blocks from alignment a."""
    n = len(inv)
    blocks = (len(c) - a) // n
    return (inv @ c[a : a + blocks * n].reshape(blocks, n).T % N).T.ravel().tolist()


def search(c: list[int], sq: dict[str, np.ndarray], ks: dict[str, np.ndarray], model: lp.NGram) -> dict[str, tuple]:
    """Return the best score and decrypt per square and stream over alignments and offsets."""
    x = np.array(c, dtype=np.int64)
    lt, lu = np.asarray(model.lt, dtype=np.float64), np.asarray(model.lu, dtype=np.float64)
    out = {}
    for sn, m in sq.items():
        inv = inverse(m)
        if inv is None:
            raise ValueError(f"{sn} is singular mod {N}")
        n = len(m)
        for a in range(n):
            for name, k in ks.items():
                offsets = 1 if len(k) == 1 else OFFSETS if len(k) > OFFSETS else len(k)
                for sign in (1, -1):
                    pre = prescan(x[: a + PREFIX], k=k, offsets=offsets, sign=sign, a=a, inv=inv, lt=lt, lu=lu)
                    best = max(
                        (float(beam(x, k, int(j), sign, a, inv, lt, lu, WIDTH)), int(j)) for j in np.argsort(-pre)[:TOP]
                    )
                    out[f"{sn} align {a}, {name} {sign:+d}, H under k"] = (best[0], f"offset {best[1]}")
            for key, val in stream_search(
                over(x, inv, a), {n2: k2 for n2, k2 in ks.items() if len(k2) > 1}, model
            ).items():
                out[f"{sn} align {a}, {key}, H over k"] = val
    return out


def encipher(plain: list[int], *, m: np.ndarray, k: np.ndarray, j: int, rng: np.random.Generator) -> list[int]:
    """Encipher block-wise by a Hill matrix, then add the key stream."""
    n = len(m)
    blocks = len(plain) // n
    h = (np.array(plain[: blocks * n]).reshape(blocks, n) @ m.T % N).ravel().tolist()
    return k1.encipher(plain=h, k=k[j:], off=0) if rng is not None else h


def _work(item: tuple) -> list[tuple]:
    i, c, cn, sq, ks = item
    real, null = search(c, sq, ks, d2.MODEL), search(cn, sq, ks, d2.MODEL)
    return [(real[n][0], null[n][0], n, i, real[n][1]) for n in real]


def main() -> None:
    """Run the planted controls, then every number square on the heads and permuted copies."""
    rng = np.random.default_rng(377)
    sq = squares()
    ks = {n: np.asarray(k, dtype=np.int64) for n, k in keys().items()} | {"none": np.zeros(1, dtype=np.int64)}
    name = next(n for n, m in sq.items() if m[0, 1] == 1311)
    print(
        f"python {sys.version.split()[0]}; squares {[(n, len(m)) for n, m in sq.items()]}; streams {len(ks)}",
        flush=True,
    )
    t0 = time.time()
    one = {name: sq[name]}
    phi = {"phi(p_n)": ks["phi(p_n)"]}
    runs, hits = [], 0
    for _ in range(10):
        s, o = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, OFFSETS))
        plant = encipher(PLAIN[3][s : s + d2.HEAD], m=sq[name], k=ks["phi(p_n)"], j=o, rng=rng)
        r = search(plant, one, phi, HELD)[f"{name} align 0, phi(p_n) +1, H under k"]
        runs.append(r[0])
        hits += r[0] >= -4.50 and abs(int(r[1].split()[1]) - o) <= 1
    print(f"control {hits} of 10, scores {sorted(round(x, 3) for x in runs)}; {time.time() - t0:.0f} s", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, sq, ks) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#377 number squares as Hill matrices ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
