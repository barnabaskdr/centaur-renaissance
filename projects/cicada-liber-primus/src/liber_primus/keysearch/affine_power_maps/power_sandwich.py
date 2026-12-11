"""Round #439: c = S(p ± k1) ± k2, S = x^e on GF(29), e coprime to 28 and above 1, k1 and k2 from #344's streams at
relative offset d. A greedy one-path pass over the first runes picks offsets, then a skip beam reads the heads; a
skip advances both streams.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.power_sandwich
"""

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines.outside_key_sources import report
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

N, SKIP, PLANTS, SHIFT = lp.N, 0.81, 10, 16
PRE, TOP, WIDTH = 40, 8, 4
EXPONENTS = tuple(e for e in range(3, 28) if math.gcd(e, 28) == 1)
DS = np.arange(-SHIFT, SHIFT + 1)


def tables(e: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the power table x^e mod 29 and its inverse permutation."""
    s = np.array([pow(x, e, N) for x in range(N)], dtype=np.int64)
    return s, np.argsort(s)


@njit(cache=True)
def beam(c, k1, k2, off, d, s1, s2, S, T, width, lt, lu):
    """Scores c at one offset pair; a skip needs the current terms to give a doublet."""
    sc, jj, a, b = np.zeros(width), np.zeros(width, np.int64), np.full(width, -1), np.full(width, -1)
    jj[0] = off + SHIFT
    live, cap = 1, 2 * width
    ns, nj, na, nb = np.zeros(cap), np.zeros(cap, np.int64), np.zeros(cap, np.int64), np.zeros(cap, np.int64)
    for i in range(len(c)):
        ci, m = c[i], 0
        for t in range(live):
            j = jj[t]
            p = (T[(ci - s2 * k2[j + d]) % N] - s1 * k1[j]) % N
            ns[m] = sc[t] + (lt[a[t], b[t], p] if a[t] >= 0 else lu[p])
            nj[m], na[m], nb[m] = j + 1, b[t], p
            m += 1
            if i and ci != c[i - 1]:
                q = (T[(ci - s2 * k2[j + 1 + d]) % N] - s1 * k1[j + 1]) % N
                if (S[(q + s1 * k1[j]) % N] + s2 * k2[j + d]) % N == c[i - 1]:
                    ns[m] = sc[t] + (lt[a[t], b[t], q] if a[t] >= 0 else lu[q])
                    nj[m], na[m], nb[m] = j + 2, b[t], q
                    m += 1
        if width == 1:
            o = 0 if m == 1 or ns[0] >= ns[1] else 1
            sc[0], jj[0], a[0], b[0] = ns[o], nj[o], na[o], nb[o]
            continue
        order = np.argsort(-ns[:m])[:width]
        live = len(order)
        for t in range(live):
            o = order[t]
            sc[t], jj[t], a[t], b[t] = ns[o], nj[o], na[o], nb[o]
    return sc[0] / len(c)


@njit(cache=True)
def scan(c, k1, k2, S, T, ds, signs, offsets, lt, lu):
    """Return the best score and offsets over relative shifts and signs for one ciphertext head."""
    best, bd, b1, b2, boff = -1e18, 0, 0, 0, 0
    head, pre = c[:PRE], np.zeros(offsets)
    for d in ds:
        for s1 in signs:
            for s2 in signs:
                for off in range(offsets):
                    pre[off] = beam(head, k1, k2, off, d, s1, s2, S, T, 1, lt, lu)
                for off in np.argsort(-pre)[:TOP]:
                    v = beam(c, k1, k2, off, d, s1, s2, S, T, WIDTH, lt, lu)
                    if v > best:
                        best, bd, b1, b2, boff = v, d, s1, s2, off
    return best, bd, b1, b2, boff


def encipher(plain: list[int], *, k1: np.ndarray, k2: np.ndarray, off: int, d: int, e: int, rng) -> np.ndarray:
    """Plants at SKIP's rate, both signs plus: a would-be doublet takes the next term of both streams."""
    S = tables(e)[0]
    j, c = off + SHIFT, []
    for p in plain:
        r = (int(S[(p + int(k1[j])) % N]) + int(k2[j + d])) % N
        j += 1
        while c and r == c[-1] and rng.random() < SKIP:
            r = (int(S[(p + int(k1[j])) % N]) + int(k2[j + d])) % N
            j += 1
        c.append(r)
    return np.array(c, dtype=np.int64)


def offsets_of(a: str, *, b: str) -> int:
    """Return the number of offsets for a stream pair, the least common multiple of primer lengths."""
    named = ("phi(p_n)", "p_n")
    return OFFSETS if a in named or b in named else math.lcm(len(runes(a)), len(runes(b)))


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    c, cn = np.array(c, dtype=np.int64), np.array(cn, dtype=np.int64)
    both, rows = np.array([1, -1]), []
    for a, k1 in ks.items():
        for b, k2 in ks.items():
            offs = offsets_of(a, b=b)
            for e in EXPONENTS:
                S, T = tables(e)
                r = scan(c, k1, k2, S, T, DS, both, offs, d2.MODEL.lt, d2.MODEL.lu)
                nl = scan(cn, k1, k2, S, T, DS, both, offs, d2.MODEL.lt, d2.MODEL.lu)
                rows.append((float(r[0]), float(nl[0]), f"{a} under, {b} over, e {e}", i, str(tuple(map(int, r[1:])))))
    return rows


def main() -> None:
    """Run the controls and the power-sandwich search over exponents and stream pairs."""
    ks = keys()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; exponents {EXPONENTS}", flush=True)
    if not min(map(len, ks.values())) > OFFSETS + 2 * SHIFT + 2 * d2.HEAD + 2:
        raise ValueError("failed check: min(map(len, ks.values())) > OFFSETS + 2 * SHIFT + 2 * d2.HEAD + 2")
    rng = np.random.default_rng(439)
    best = -99.0
    for a, b in (("phi(p_n)", "p_n"), ("phi(p_n)", "phi(p_n)"), ("DIVINITY", "p_n"), ("DIVINITY", "CIRCUMFERENCE")):
        runs = []
        one = np.array([1])
        for _ in range(PLANTS):
            s, e = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.choice(EXPONENTS))
            off, d = int(rng.integers(0, offsets_of(a, b=b))), int(rng.choice(DS))
            plant = encipher(PLAIN[3][s : s + d2.HEAD], k1=ks[a], k2=ks[b], off=off, d=d, e=e, rng=rng)
            S, T = tables(e)
            runs.append(
                float(scan(plant, ks[a], ks[b], S, T, np.array([d]), one, offsets_of(a, b=b), HELD.lt, HELD.lu)[0])
            )
        best = max(best, *runs)
        print(f"controls {a} under {b}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    report(label=f"#439 substitution sandwich ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
