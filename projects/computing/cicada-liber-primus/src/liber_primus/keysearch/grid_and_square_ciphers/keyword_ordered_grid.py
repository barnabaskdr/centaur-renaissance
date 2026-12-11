"""Round #364: #347's Polybius coordinate addition with the grid's cells ordered by a keyword from the solved pages
first, the rest in Gematria order, under φ(p_n), p_n and the primers with the skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.keyword_ordered_grid
"""

import itertools
import os
import sys
import time

import numpy as np
from numba import njit, prange

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers.polybius_coordinates import EMPTY, VARIANTS, decrypt, table
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

PREFIX = 60
PRE_WIDTH = 8
LONG = ("phi(p_n)", "p_n")  # the primers repeat, so 16 offsets cover every start of each


def order(word: list[int]) -> np.ndarray:
    """Return the rune order with the keyword runes first and the rest in Gematria order."""
    seen = list(dict.fromkeys(word))
    return np.array(seen + [r for r in range(lp.N) if r not in seen])


def tables(v: tuple, word: list[int]) -> tuple[np.ndarray, list, np.ndarray]:
    """Return the coordinate-addition tables for a grid ordered by a keyword."""
    o = order(word)
    cell = np.argsort(o)
    e = table(rc=v[0], op=v[1])
    grid = e[cell[:, None], cell[None, :]]
    out = np.where(grid == EMPTY, -1 if v[2] == "advance" else 0, np.where(grid == EMPTY, 0, o[np.minimum(grid, 28)]))
    inv = [[[p for p in range(lp.N) if out[p, k] == c] for k in range(lp.N)] for c in range(lp.N)]
    pre = np.array([[(inv[c][k] or [0])[0] for k in range(lp.N)] for c in range(lp.N)])
    return out, inv, pre


def words() -> dict[str, list[int]]:
    """Return the keywords as rune lists, plus the plain Gematria order."""
    return {"Gematria order": []} | {w: runes(w) for w in k1.PRIMERS}


@njit(cache=False)
def prefix(c, k, j0, out, inv, lt, lu, width):
    """Return #347's beam score on a short head, so an empty cell or a skip there does not lose the offset."""
    n = len(c)
    sc, jj, a, b, em = (
        np.full(width, -1e18),
        np.full(width, j0),
        np.full(width, -1),
        np.full(width, -1),
        np.zeros(width, np.int64),
    )
    sc[0] = 0.0
    alive = 1
    big = 4 * width
    cs, cj, ca, cb, ce = (
        np.zeros(big),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
    )
    for i in range(n):
        t = 0
        x = c[i]
        for s in range(alive):
            kj, kn = k[jj[s] % len(k)], k[(jj[s] + 1) % len(k)]
            for m in range(2):
                q = inv[x, kj, m]
                if q < 0:
                    continue
                inc = lt[a[s], b[s], q] if em[s] >= 2 else lu[q]
                cs[t], cj[t], ca[t], cb[t], ce[t] = sc[s] + inc, jj[s] + 1, b[s], q, em[s] + 1
                t += 1
            for m in range(2):
                q = inv[x, kn, m]
                if q < 0 or not (out[q, kj] == -1 or (i > 0 and out[q, kj] == c[i - 1])):
                    continue
                inc = lt[a[s], b[s], q] if em[s] >= 2 else lu[q]
                cs[t], cj[t], ca[t], cb[t], ce[t] = sc[s] + inc, jj[s] + 2, b[s], q, em[s] + 1
                t += 1
        if t == 0:
            return -99.0
        keep = np.argsort(-cs[:t])[:width]
        alive = len(keep)
        for w in range(alive):
            q = keep[w]
            sc[w], jj[w], a[w], b[w], em[w] = cs[q], cj[q], ca[q], cb[q], ce[q]
    return sc[0] / n


@njit(parallel=True, cache=False)
def prescan(c, k, offsets, out, inv, lt, lu, width):
    """Return the prefix beam score at each offset in parallel."""
    res = np.zeros(offsets)
    for j in prange(offsets):
        res[j] = prefix(c, k, j, out, inv, lt, lu, width)
    return res


def padded(inv: list) -> np.ndarray:
    """Return the inverse table padded to two candidates per cell with -1."""
    out = np.full((lp.N, lp.N, 2), -1, dtype=np.int64)
    for c, k in itertools.product(range(lp.N), repeat=2):
        for m, r in enumerate(inv[c][k][:2]):
            out[c, k, m] = r
    return out


def search(c: list[int], ks: dict[str, np.ndarray], ws: dict[str, list[int]], vs: list, model: lp.NGram) -> tuple:
    """Return the best score and decrypt over keywords, variants and streams."""
    best = (-99.0, "")
    head = np.array(c[:PREFIX], dtype=np.int64)
    lt, lu = np.asarray(model.lt, dtype=np.float64), np.asarray(model.lu, dtype=np.float64)
    for (wn, w), v in itertools.product(ws.items(), vs):
        tb = tables(v=v, word=w)
        inv = padded(tb[1])
        for name, k in ks.items():
            ki = np.asarray(k, dtype=np.int64)
            pre = prescan(
                head, k=ki, offsets=OFFSETS if name in LONG else 16, out=tb[0], inv=inv, lt=lt, lu=lu, width=PRE_WIDTH
            )
            for j in np.argsort(-pre)[:TOP]:
                sc, p = decrypt(c=c, k=k[int(j) :], tb=tb, model=model)
                if sc > best[0]:
                    best = (sc, f"{wn} {v} {name} offset {int(j)} :: {lp.latin(p[:30])}")
    return best


def encipher(plain: list[int], *, k: np.ndarray, tb: tuple, rng: np.random.Generator) -> list[int]:
    """Encipher by coordinate addition, redrawing where the table is empty or a doublet arises."""
    out, c, j = tb[0], [], 1234
    for x in plain:
        y = out[x, k[j]]
        j += 1
        while y == -1 or (c and y == c[-1] and rng.random() < 0.81):
            y = out[x, k[j]]
            j += 1
        c.append(int(y))
    return c


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    ks, ws = keys(), words()
    r, n = search(c, ks, ws, VARIANTS, d2.MODEL), search(cn, ks, ws, VARIANTS, d2.MODEL)
    return r[0], n[0], "keyed grid", i, r[1]


def main() -> None:
    """Run the planted control, then the keyword-ordered grids on the heads and permuted copies."""
    rng = np.random.default_rng(364)
    ks, ws = keys(), words()
    phi = {"phi(p_n)": ks["phi(p_n)"]}
    v = ((5, 6), 1, "advance")
    w = "DIVINITY"
    ctrl, found = (-99.0, ""), 0
    t = time.time()
    for _ in range(10):
        plant = encipher(PLAIN[3][: d2.HEAD], k=ks["phi(p_n)"], tb=tables(v=v, word=ws[w]), rng=rng)
        r = search(plant, phi, {w: ws[w]}, [v], HELD)
        found += "offset 1234 " in r[1] or "offset 1233 " in r[1] or "offset 1235 " in r[1]
        ctrl = max(ctrl, r) if found else r
    print(f"python {sys.version.split()[0]}; keywords {list(ws)}; variants {len(VARIANTS)}", flush=True)
    print(
        f"control: {found} of 10 plants found; best {ctrl[0]:.3f} {ctrl[1][:80]}; {time.time() - t:.1f} s", flush=True
    )
    if os.environ.get("CONTROLS_ONLY"):
        return
    items = [(i, list(c), list(dshuffle(np.array(c), rng=rng))) for i, c, _ in d2.CIPHERS]
    rows = [_work(item) for item in items]
    k1.report(label=f"#364 keyed Polybius grids ({len(rows)} heads)", rows=rows, ctrl=ctrl[0])


if __name__ == "__main__":
    main()
