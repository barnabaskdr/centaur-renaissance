"""Round #357: cipher runes that consume no key (uniform nulls at q 0.10 after enciphering) under φ(p_n), p_n and the
primers, by a beam with real, skip and null moves; prefilter on 60 runes, then the whole head.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.null_runes_no_key
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

Q = 0.10
PREFILTER = 60
PRE_WIDTH = 16
WIDTH = 64
LAM_NULL = float(np.log2(Q / lp.N))
LAM_REAL = float(np.log2(1 - Q))


@njit(cache=False)
def beam(c, k, j0, sign, lt, lu, width, lam_null, lam_real):
    """Return (penalised score, trigram sum, emitted runes, plaintext); states hold key index, last runes and rune c."""
    n, m, big = len(c), len(k), 3 * width
    sc = np.full(width, -1e18)
    sc[0] = 0.0
    tri, jj = np.zeros(width), np.full(width, j0)
    a, b, lr, em = np.full(width, -1), np.full(width, -1), np.full(width, -1), np.zeros(width, np.int64)
    nl = np.zeros(width, np.bool_)
    parent = np.zeros((n, width), np.int32)
    emit = np.zeros((n, width), np.int8)
    alive = 1
    cs, ct, cj, cb, cp, cl, ce, cn, cv = (
        np.zeros(big),
        np.zeros(big),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.bool_),
        np.zeros(big, np.int64),
    )
    for i in range(n):
        x, t = int(c[i]), 0
        for s in range(alive):
            j = int(jj[s])
            for move in range(3):
                j2 = j
                if move == 0:
                    r, j2 = (x - sign * int(k[j % m])) % 29, j + 1
                elif move == 1:
                    r, j2 = (x - sign * int(k[(j + 1) % m])) % 29, j + 2
                    if lr[s] < 0 or (r + sign * int(k[j % m])) % 29 != lr[s]:
                        continue
                else:
                    if nl[s]:
                        continue
                    cs[t], ct[t], cj[t], cb[t], cp[t], cl[t], ce[t] = sc[s] + lam_null, tri[s], j, -1, s, lr[s], em[s]
                    cn[t], cv[t] = True, -1
                    t += 1
                    continue
                inc = lt[a[s], b[s], r] if em[s] >= 2 else lu[r]
                cs[t], ct[t], cj[t], cb[t], cp[t], cl[t], ce[t] = (
                    sc[s] + inc + lam_real,
                    tri[s] + inc,
                    j2,
                    r,
                    s,
                    x,
                    em[s] + 1,
                )
                cn[t], cv[t] = False, r
                t += 1
        keep = np.argsort(-cs[:t])[:width]
        oa, ob = a.copy(), b.copy()
        alive = len(keep)
        for w, q in enumerate(keep):
            p = int(cp[q])
            sc[w], tri[w], jj[w], lr[w], em[w], nl[w] = cs[q], ct[q], cj[q], cl[q], ce[q], cn[q]
            parent[i, w], emit[i, w] = p, cv[q]
            if cv[q] >= 0:
                a[w], b[w] = ob[p], cv[q]
            else:
                a[w], b[w] = oa[p], ob[p]
    w, out = 0, []
    for i in range(n - 1, -1, -1):
        if emit[i, w] >= 0:
            out.append(int(emit[i, w]))
        w = int(parent[i, w])
    out.reverse()
    return sc[0], tri[0], int(em[0]), out


@njit(cache=False)
def prefilter(c, k, sign, lt, lu, offsets, width, lam_null, lam_real):
    """Return each offset's penalised score on the short head."""
    out = np.zeros(offsets)
    for j0 in range(offsets):
        out[j0] = beam(c, k, j0, sign, lt, lu, width, lam_null, lam_real)[0]
    return out


def search(c: list[int], ks: dict[str, np.ndarray], model: lp.NGram) -> tuple[float, str]:
    """Return the best score and decrypt per stream, prefiltered on the first runes then beamed."""
    head, short = np.array(c, dtype=np.int64), np.array(c[:PREFILTER], dtype=np.int64)
    lt, lu = np.asarray(model.lt, dtype=np.float64), np.asarray(model.lu, dtype=np.float64)
    best, top = (-99.0, ""), -1e18
    for name, k in ks.items():
        k = np.asarray(k, dtype=np.int64)
        for sign in (1, -1):
            pre = prefilter(short, k, sign, lt, lu, OFFSETS, PRE_WIDTH, LAM_NULL, LAM_REAL)
            for j0 in np.argsort(-pre)[:TOP]:
                pen, tri, em, p = beam(head, k, int(j0), sign, lt, lu, WIDTH, LAM_NULL, LAM_REAL)
                if pen > top:
                    top = pen
                    best = (
                        tri / max(em, 1),
                        f"{name} sign {sign:+d} offset {int(j0)} runes {em} :: {lp.latin(p[:30])}",
                    )
    return best


def encipher(plain: list[int], *, k: np.ndarray, q: float, rng: np.random.Generator, size: int) -> list[int]:
    """Encipher then insert uniform null runes at rate q that consume no key."""
    out, real, j = [], -1, 1234
    for x in plain:
        y = (x + int(k[j])) % lp.N
        j += 1
        while y == real:
            y = (x + int(k[j])) % lp.N
            j += 1
        real = y
        out.append(y)
        if rng.random() < q:
            out.append(int(rng.integers(lp.N)))
    return out[:size]


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    ks = keys()
    r, n = search(c=c, ks=ks, model=d2.MODEL), search(c=cn, ks=ks, model=d2.MODEL)
    return r[0], n[0], "nulls", i, r[1]


def main() -> None:
    """Run the planted controls at both null rates, then the search on the heads and copies."""
    rng = np.random.default_rng(357)
    phi = keys()["phi(p_n)"]
    ctrl = {}
    for q in (0.10, 0.05):
        plant = encipher(plain=PLAIN[3], k=phi, q=q, rng=rng, size=d2.HEAD)
        t = time.time()
        r = search(c=plant, ks={"phi(p_n)": phi}, model=HELD)
        ctrl[q] = r
        print(f"control q {q}: {r[0]:.3f} {r[1][:90]}; {time.time() - t:.0f} s", flush=True)
    print(f"python {sys.version.split()[0]}; streams {len(keys())}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    items = [(i, list(c), list(dshuffle(np.array(c), rng=rng))) for i, c, _ in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, items))
    k1.report(label=f"#357 nulls, skip rule ({len(rows)} heads)", rows=rows, ctrl=ctrl[0.10][0])


if __name__ == "__main__":
    main()
