"""Round #354: rune indices enciphered as p ± k mod 32 or 31, repeated while the result is 29 or above (cycle-walking),
under φ(p_n) and p_n mod M and the primers, with #347's prefilter and skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.cycle_walking_rune_indices
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers.polybius_coordinates import decrypt
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

VARIANTS = list(itertools.product((32, 31), (1, -1)))


def tables(m: int, op: int) -> tuple[np.ndarray, list, np.ndarray]:
    """Return the cycle-walk encipher table, its inverse and the empty marker for a modulus and sign."""
    out = np.zeros((lp.N, m), dtype=np.int64)
    for p, k in itertools.product(range(lp.N), range(m)):
        x = (p + op * k) % m
        while x >= lp.N:
            x = (x + op * k) % m
        out[p, k] = x
    inv = [[[p for p in range(lp.N) if out[p, k] == c] for k in range(m)] for c in range(lp.N)]
    pre = np.array([[(inv[c][k] or [0])[0] for k in range(m)] for c in range(lp.N)])
    return out, inv, pre


def streams(m: int) -> dict[str, np.ndarray]:
    """Return φ(p_n), p_n and the primer streams reduced mod M."""
    base = {name: k for name, k in keys().items() if name not in ("phi(p_n)", "p_n")}
    return {"phi(p_n)": (P - 1) % m, "p_n": P % m} | base


def search(c: list[int], model: lp.NGram, only: tuple | None = None) -> tuple[float, str]:
    """Return the best score and decrypt over the variants, or one variant when given."""
    best = (-99.0, "")
    for v in [only] if only else VARIANTS:
        tb = tables(m=v[0], op=v[1])
        ks = {"phi(p_n)": streams(m=v[0])["phi(p_n)"]} if only else streams(m=v[0])
        for name, k in ks.items():
            win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE - 1], PRE)
            pre = model.score_batch(tb[2][np.array(c[:PRE])[None, :], win])
            for j in np.argsort(-pre)[:TOP]:
                sc, p = decrypt(c=c, k=k[int(j) :], tb=tb, model=model)
                if sc > best[0]:
                    best = (sc, f"M {v[0]} sign {v[1]:+d} {name} offset {int(j)} :: {lp.latin(p[:30])}")
    return best


def encipher(plain: list[int], *, k: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Encipher by cycle-walking addition mod 32 under the key stream."""
    out, _, _ = tables(m=32, op=1)
    c, j = [], 1234
    for x in plain:
        y = out[x, k[j]]
        j += 1
        while c and y == c[-1] and rng.random() < 0.81:
            y = out[x, k[j]]
            j += 1
        c.append(int(y))
    return c


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    r, n = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return r[0], n[0], "cycle-walk", i, r[1]


def main() -> None:
    """Run the planted control, then every cycle-walking variant on the heads and copies."""
    rng = np.random.default_rng(354)
    plant = encipher(plain=PLAIN[3][: d2.HEAD], k=streams(m=32)["phi(p_n)"], rng=rng)
    ctrl = search(c=plant, model=HELD, only=(32, 1))
    print(
        f"python {sys.version.split()[0]}; variants {len(VARIANTS)}; control {ctrl[0]:.3f} {ctrl[1][:60]}", flush=True
    )
    items = [(i, list(c), list(dshuffle(np.array(c), rng=rng))) for i, c, _ in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, items))
    k1.report(label=f"#354 mod-32 or mod-31 cycle-walking ({len(rows)} heads)", rows=rows, ctrl=ctrl[0])


if __name__ == "__main__":
    main()
