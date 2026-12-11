"""Round #375: a would-be doublet swaps k_j and k_(j+1) instead of dropping k_j, so no key value is lost and the stream
keeps its alignment, searched by a beam under φ(p_n), p_n and the primers on the eight heads and copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.doublet_key_swap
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
N = lp.N


@njit(cache=False)
def beam(c, k, j0, sign, lt, lu, width, back):
    """Return the score per rune; a state's pending value is the key held back by a swap, -1 if none."""
    n, big = len(c), 2 * width
    sc, jj, pend, a, b = (
        np.full(width, -1e18),
        np.full(width, j0),
        np.full(width, -1),
        np.full(width, -1),
        np.full(width, -1),
    )
    sc[0] = 0.0
    alive, m = 1, len(k)
    cs, cj, cp, ca, cb, par = (
        np.zeros(big),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
        np.zeros(big, np.int64),
    )
    trail, runes = np.zeros((n, width), np.int64), np.zeros((n, width), np.int64)
    for i in range(n):
        t = 0
        x = c[i]
        for s in range(alive):
            use = pend[s] if pend[s] >= 0 else k[jj[s] % m]
            q = (x - sign * use) % N
            cs[t] = sc[s] + (lt[a[s], b[s], q] if a[s] >= 0 else lu[q])
            cj[t], cp[t], ca[t], cb[t], par[t] = jj[s] + 1, -1, b[s], q, s
            t += 1
            if pend[s] < 0 and i > 0:
                kn = k[(jj[s] + 1) % m]
                q = (x - sign * kn) % N
                if (q + sign * use) % N == c[i - 1]:
                    cs[t] = sc[s] + (lt[a[s], b[s], q] if a[s] >= 0 else lu[q])
                    cj[t], cp[t], ca[t], cb[t], par[t] = jj[s] + 1, use, b[s], q, s
                    t += 1
        keep = np.argsort(-cs[:t])[:width]
        alive = len(keep)
        for w in range(alive):
            q = keep[w]
            sc[w], jj[w], pend[w], a[w], b[w] = cs[q], cj[q], cp[q], ca[q], cb[q]
            trail[i, w], runes[i, w] = par[q], cb[q]
    if len(back) == n:
        w = 0
        for i in range(n - 1, -1, -1):
            back[i] = runes[i, w]
            w = trail[i, w]
    return sc[0] / n


@njit(parallel=True, cache=False)
def prescan(c, k, offsets, sign, lt, lu, width):
    """Return the beam score of the head at each offset in parallel."""
    res = np.full(offsets, -99.0)
    empty = np.zeros(0, np.int64)
    for j in prange(offsets):
        res[j] = beam(c, k, j, sign, lt, lu, width, empty)
    return res


def search(c: list[int], ks: dict[str, np.ndarray], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Return the best score and decrypt per stream, prescanning offsets and then beaming the best."""
    x = np.array(c, dtype=np.int64)
    lt, lu = np.asarray(model.lt, dtype=np.float64), np.asarray(model.lu, dtype=np.float64)
    out = {}
    for name, k in ks.items():
        offsets = OFFSETS if len(k) > OFFSETS else len(k)
        for sign in (1, -1):
            pre = prescan(x[:PREFIX], k=k, offsets=offsets, sign=sign, lt=lt, lu=lu, width=WIDTH)
            best = (-99.0, "")
            back = np.zeros(len(x), np.int64)
            for j in np.argsort(-pre)[:TOP]:
                sc = beam(x, k, int(j), sign, lt, lu, WIDTH, back)
                if sc > best[0]:
                    best = (float(sc), f"offset {int(j)} :: {lp.latin(back[:30].tolist())}")
            out[f"{name}, sign {sign:+d}"] = best
    return out


def encipher(plain: list[int], *, k: np.ndarray, j: int, rng: np.random.Generator, rate: float = 0.81) -> list[int]:
    """Encipher with a would-be doublet swapping two adjacent key values."""
    out: list[int] = []
    held = -1
    for p in plain:
        if held >= 0:
            out.append((p + held) % N)
            held = -1
            j += 1
            continue
        y = (p + int(k[j % len(k)])) % N
        if out and y == out[-1] and rng.random() < rate:
            held = int(k[j % len(k)])
            y = (p + int(k[(j + 1) % len(k)])) % N
        out.append(y)
        j += 1
    return out


def main() -> None:
    """Run the planted controls, then the key-swap search on the heads and permuted copies."""
    rng = np.random.default_rng(375)
    ks = {n: np.asarray(k, dtype=np.int64) for n, k in keys().items()}
    phi = {"phi(p_n)": ks["phi(p_n)"]}
    t0 = time.time()
    found, top = 0, -99.0
    for _ in range(10):
        s, o = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, OFFSETS))
        plant = encipher(PLAIN[3][s : s + d2.HEAD], k=ks["phi(p_n)"], j=o, rng=rng)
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
    k1.report(label=f"#375 key swap ({len(rows)} searches)", rows=rows, ctrl=top)


if __name__ == "__main__":
    main()
