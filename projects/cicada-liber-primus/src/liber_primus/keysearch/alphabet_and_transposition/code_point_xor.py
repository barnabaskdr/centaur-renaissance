"""Round #325: rune code-point offsets (U+16A0 base) XORed with φ(p), p or a primer, the key advancing past non-runes
and doublets; a greedy decode over all offsets, then a beam of up to 24 advances per rune, against permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.alphabet_and_transposition.code_point_xor
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

PRE, TOP, OFFSETS, T, WIDTH, LENGTH = 30, 8, 5000, 24, 64, 8000
OFF = np.array([ord(r) - 0x16A0 for r in lp.RUNES])
INV = np.full(128, -1)
INV[OFF] = np.arange(lp.N)
_SIEVE = np.ones(90_000, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 300):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
_P = np.flatnonzero(_SIEVE)[:LENGTH]
KEYS = {"phi(p)": (_P - 1) % lp.N, "p": _P % lp.N} | {w: np.resize(np.array(runes(w)), LENGTH) for w in k1.PRIMERS}


def encipher(p: list[int], *, k: np.ndarray, off: int) -> list[int]:
    """Encipher by XORing code-point offsets with the key, advancing past non-runes and doublets."""
    out, j, prev = [], off, -1
    for x in OFF[p]:
        while True:
            y = INV[x ^ k[j]]
            j += 1
            if y >= 0 and y != prev:
                out.append(int(y))
                prev = int(y)
                break
    return out


def options(y: int, *, prev: int, k: np.ndarray, j: int) -> list[tuple[int, int]]:
    """Return the plaintext runes and key advances that decode a cipher rune at a key position."""
    out = []
    for t in range(T):
        x = OFF[y] ^ k[j + t]
        if INV[x] < 0:
            continue
        if all(INV[x ^ k[j + u]] < 0 or INV[x ^ k[j + u]] == prev for u in range(t)):
            out.append((int(INV[x]), j + t + 1))
    return out


def greedy(c: list[int], k: np.ndarray) -> np.ndarray:
    """Decode the first runes greedily at every offset and return the decodes."""
    j = np.arange(OFFSETS)
    out = np.zeros((OFFSETS, PRE), dtype=np.int64)
    for i, y in enumerate(c[:PRE]):
        prev = c[i - 1] if i else -1
        done = np.zeros(OFFSETS, dtype=bool)
        nj = j + 1
        for t in range(T):
            x = OFF[y] ^ k[j + t]
            ok = (INV[x] >= 0) & ~done
            for u in range(t):
                z = INV[x ^ k[j + u]]
                ok &= (z < 0) | (z == prev)
            out[ok, i] = INV[x[ok]]
            nj[ok] = j[ok] + t + 1
            done |= ok
        j = nj
    return out


def beam(c: list[int], k: np.ndarray, off: int, model: lp.NGram) -> tuple[float, tuple]:
    """Decode a ciphertext with a beam over key advances from one offset."""
    beams = [(0.0, off, ())]
    for i, y in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            for r, j2 in options(y=y, prev=c[i - 1] if i else -1, k=k, j=j):
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:WIDTH]
        if not beams:
            return -99.0, ()
    return beams[0][0] / len(c), beams[0][2]


def search(c: list[int], model: lp.NGram) -> tuple[float, str]:
    """Search every key with the greedy prefilter and the beam on the top offsets."""
    out = (-99.0, "")
    for name, k in KEYS.items():
        pre = model.score_batch(greedy(c=c, k=k))
        for off in np.argsort(-pre)[:TOP]:
            sc, p = beam(c=c, k=k, off=int(off), model=model)
            if sc > out[0]:
                out = (sc, f"{name} offset {int(off)} :: {lp.latin(list(p[:30]))}")
    return out


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    r, n = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return (r[0], n[0], "code-point xor", i, r[1])


def main() -> None:
    """Run the planted control and the code-point XOR search on the heads and copies."""
    plant = encipher(p=PLAIN[3][: d2.HEAD], k=KEYS["phi(p)"], off=1234)
    ctrl = search(c=plant, model=HELD)
    print(f"python {sys.version.split()[0]}; offsets {OFF.tolist()}; control {ctrl[0]:.3f} ({ctrl[1]})", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, [(i, list(c), list(cn)) for i, c, cn in d2.CIPHERS]))
    k1.report(label=f"#325 code-point XOR with advances ({len(rows)} heads)", rows=rows, ctrl=ctrl[0])


if __name__ == "__main__":
    main()
