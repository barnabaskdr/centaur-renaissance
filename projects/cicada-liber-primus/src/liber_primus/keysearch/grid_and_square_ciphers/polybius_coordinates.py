"""Round #347: runes in a 5 × 6 or 6 × 5 Gematria-order grid, key coordinates added or subtracted row and column-wise,
the empty cell advancing the key or written as rune 0, φ(p_n), p_n and primers, prefilter then a skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.polybius_coordinates
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import BEAM, dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

EMPTY = 29
VARIANTS = list(itertools.product(((5, 6), (6, 5)), (1, -1), ("advance", "wrap")))


def table(rc: tuple[int, int], op: int) -> np.ndarray:
    """Return the grid coordinate-addition table for a grid shape and sign."""
    r, c = rc
    e = np.zeros((lp.N, lp.N), dtype=np.int64)
    for p, k in itertools.product(range(lp.N), repeat=2):
        e[p, k] = (p // c + op * (k // c)) % r * c + (p % c + op * (k % c)) % c
    return e


def tables(v: tuple) -> tuple[np.ndarray, list, np.ndarray]:
    """Return the encipher table, its inverse lists and a first-candidate table for a variant."""
    e = table(rc=v[0], op=v[1])
    out = np.where(e == EMPTY, -1 if v[2] == "advance" else 0, e)
    inv = [[[p for p in range(lp.N) if out[p, k] == c] for k in range(lp.N)] for c in range(lp.N)]
    pre = np.array([[(inv[c][k] or [0])[0] for k in range(lp.N)] for c in range(lp.N)])
    return out, inv, pre


def decrypt(c: list[int], *, k: np.ndarray, tb: tuple, model: lp.NGram) -> tuple[float, list[int]]:
    """Decrypt by skip beam over the coordinate-addition table."""
    out, inv, _ = tb
    beams = [(0.0, 0, ())]
    for i, ci in enumerate(c):
        nxt = []
        for sc, j, p in beams:
            kj, kn = int(k[j % len(k)]), int(k[(j + 1) % len(k)])
            opts = [(r, j + 1) for r in inv[ci][kj]]
            opts += [(q, j + 2) for q in inv[ci][kn] if out[q, kj] == -1 or (i and out[q, kj] == c[i - 1])]
            for r, j2 in opts:
                inc = model.lt[p[-2], p[-1], r] if len(p) >= 2 else model.lu[r]
                nxt.append((sc + float(inc), j2, (*p, r)))
        beams = sorted(nxt, key=lambda b: -b[0])[:BEAM]
    if not beams:
        return -99.0, []
    return beams[0][0] / len(c), list(beams[0][2])


def search(c: list[int], ks: dict[str, np.ndarray], model: lp.NGram) -> tuple[float, str]:
    """Return the best score and decrypt over the variants and streams, prefiltered by start."""
    best = (-99.0, "")
    for v in VARIANTS:
        tb = tables(v=v)
        for name, k in ks.items():
            win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE - 1], PRE)
            pre = model.score_batch(tb[2][np.array(c[:PRE])[None, :], win])
            for j in np.argsort(-pre)[:TOP]:
                sc, p = decrypt(c=c, k=k[int(j) :], tb=tb, model=model)
                if sc > best[0]:
                    best = (sc, f"{v} {name} offset {int(j)} :: {lp.latin(p[:30])}")
    return best


def encipher(plain: list[int], *, k: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Encipher by coordinate addition, redrawing at the empty cell and at doublets."""
    out, _, _ = tables(v=((5, 6), 1, "advance"))
    c, j = [], 1234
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
    ks = keys()
    r, n = search(c=c, ks=ks, model=d2.MODEL), search(c=cn, ks=ks, model=d2.MODEL)
    return r[0], n[0], "polybius", i, r[1]


def main() -> None:
    """Run the planted control, then the Polybius variants on the heads and permuted copies."""
    rng = np.random.default_rng(347)
    k = keys()["phi(p_n)"]
    plant = encipher(plain=PLAIN[3][: d2.HEAD], k=k, rng=rng)
    ctrl = search(c=plant, ks={"phi(p_n)": k}, model=HELD)
    print(
        f"python {sys.version.split()[0]}; variants {len(VARIANTS)}; control {ctrl[0]:.3f} {ctrl[1][:60]}", flush=True
    )
    items = [(i, list(c), list(dshuffle(np.array(c), rng=rng))) for i, c, _ in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, items))
    k1.report(label=f"#347 Polybius addition over Z5 x Z6 ({len(rows)} heads)", rows=rows, ctrl=ctrl[0])


if __name__ == "__main__":
    main()
