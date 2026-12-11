"""Round #373: the chain c_i = c_(i-1) + k_i (v_i + v_(i-1)) mod 29, v a rune's prime value, decoded from every start
rune under φ(p_n), p_n and the primers by a beam, since prime values collide mod 29, on the eight heads and copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.chained_step_models.prime_value_chain
"""

import os
import sys
import time

import numpy as np
from numba import njit, prange

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, TOP
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

PREFIX, WIDTH = 60, 8
lp_n = lp.N
V = np.array(lp.primes(lp.N), dtype=np.int64) % lp.N
INV = np.array([0] + [pow(x, -1, lp.N) for x in range(1, lp.N)], dtype=np.int64)
CAND = np.full((lp.N, 4), -1, dtype=np.int64)
for _r in range(lp.N):
    _m = np.flatnonzero(_r == V)
    CAND[_r, : len(_m)] = _m


@njit(cache=False)
def beam(c, k, j, sign, start, lt, lu, width, back):
    """Return the beam's score per rune; back, if non-empty, receives the decoded runes."""
    n, big = len(c), width * lp_n
    sc, a, b = np.full(width, -1e18), np.full(width, -1), np.full(width, -1)
    sc[0], b[0] = lu[start], start
    alive = 1
    cs, ca, cb, par = np.zeros(big), np.zeros(big, np.int64), np.zeros(big, np.int64), np.zeros(big, np.int64)
    trail, runes = np.zeros((n, width), np.int64), np.zeros((n, width), np.int64)
    runes[0, 0] = start
    for i in range(1, n):
        d = (c[i] - c[i - 1]) % lp_n
        ki = (sign * k[(j + i) % len(k)]) % lp_n
        if ki == 0 and d != 0:
            return -99.0
        t = 0
        for s in range(alive):
            if ki == 0:
                opts = range(lp_n)
                single = -1
            else:
                single = (d * INV[ki] - V[b[s]]) % lp_n
                opts = range(4)
            for m in opts:
                q = m if single < 0 else CAND[single, m]
                if q < 0:
                    continue
                inc = lt[a[s], b[s], q] if a[s] >= 0 else lu[q]
                cs[t], ca[t], cb[t], par[t] = sc[s] + inc, b[s], q, s
                t += 1
        if t == 0:
            return -99.0
        keep = np.argsort(-cs[:t])[:width]
        alive = len(keep)
        for w in range(alive):
            q = keep[w]
            sc[w], a[w], b[w] = cs[q], ca[q], cb[q]
            trail[i, w], runes[i, w] = par[q], cb[q]
    if len(back) == n:
        w = 0
        for i in range(n - 1, -1, -1):
            back[i] = runes[i, w]
            w = trail[i, w]
    return sc[0] / n


@njit(parallel=True, cache=False)
def prescan(c, k, offsets, sign, lt, lu, width):
    """Score every offset by the best beam over all start runes."""
    res = np.full(offsets, -99.0)
    empty = np.zeros(0, np.int64)
    for j in prange(offsets):
        for s in range(lp_n):
            res[j] = max(res[j], beam(c, k, j, sign, s, lt, lu, width, empty))
    return res


def search(c: list[int], ks: dict[str, np.ndarray], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Search every key stream with the prescan and the full beam."""
    x = np.array(c, dtype=np.int64)
    lt, lu = np.asarray(model.lt, dtype=np.float64), np.asarray(model.lu, dtype=np.float64)
    out = {}
    for name, k in ks.items():
        ki = np.asarray(k, dtype=np.int64)
        offsets = OFFSETS if len(ki) > OFFSETS else len(ki)
        for sign in (1, -1):
            pre = prescan(x[:PREFIX], k=ki, offsets=offsets, sign=sign, lt=lt, lu=lu, width=WIDTH)
            best = (-99.0, "")
            back = np.zeros(len(x), np.int64)
            for j in np.argsort(-pre)[:TOP]:
                for s in range(lp.N):
                    sc = beam(x, ki, int(j), sign, s, lt, lu, WIDTH, back)
                    if sc > best[0]:
                        best = (float(sc), f"offset {int(j)} :: {lp.latin(back[:30].tolist())}")
            out[f"{name}, sign {sign:+d}"] = best
    return out


def encipher(plain: list[int], *, k: np.ndarray, j: int, c0: int) -> list[int]:
    """Encipher by chaining the prime-value sums of adjacent runes times the key."""
    out = [c0]
    for i in range(1, len(plain)):
        out.append(int(out[-1] + k[(j + i) % len(k)] * (V[plain[i]] + V[plain[i - 1]])) % lp.N)
    return out


def main() -> None:
    """Run the planted controls and the prime-value chain search on the heads and copies."""
    rng = np.random.default_rng(373)
    ks = {n: k[k % lp.N != 0] for n, k in ((n, np.asarray(k, dtype=np.int64)) for n, k in keys().items())}
    phi = {"phi(p_n)": np.asarray(ks["phi(p_n)"], dtype=np.int64)}
    t0 = time.time()
    found, top = 0, -99.0
    for _ in range(10):
        s, o = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, OFFSETS))
        plant = encipher(PLAIN[3][s : s + d2.HEAD], k=phi["phi(p_n)"], j=o, c0=int(rng.integers(lp.N)))
        sc, desc = search(plant, phi, HELD)["phi(p_n), sign +1"]
        top = max(top, sc)
        found += sc >= -4.50 and abs(int(desc.split()[1]) - o) <= 1
    print(
        f"python {sys.version.split()[0]}; streams {len(ks)}; control {found} of 10, best {top:.3f}; {time.time() - t0:.0f} s",
        flush=True,
    )
    if os.environ.get("CONTROLS_ONLY"):
        return
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, null = search(c, ks, d2.MODEL), search(cn, ks, d2.MODEL)
        rows += [(real[n][0], null[n][0], n, i, real[n][1]) for n in real]
    k1.report(label=f"#373 pair-sum chain, t = 0 ({len(rows)} searches)", rows=rows, ctrl=top)


if __name__ == "__main__":
    main()
