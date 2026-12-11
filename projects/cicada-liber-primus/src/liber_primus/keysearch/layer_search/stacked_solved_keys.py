"""Round #276: DIVINITY, FIRFUMFERENFE and the φ(prime) stream summed two or three at a time, every sign and phase,
plaintext as is or Atbashed, a 30-rune prefilter then the skip beam on the eight heads beside permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.stacked_solved_keys
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

PRE, TOP, PHASES = 30, 8, 1000
D, F = np.array(runes("DIVINITY")), np.array(runes("FIRFUMFERENFE"))
PHI = np.array([(p - 1) % lp.N for p in lp.primes(PHASES + 2 * d2.HEAD + 400)], dtype=np.int64)
SETS = {"D+F": (0, 1), "D+phi": (0, 2), "F+phi": (1, 2), "D+F+phi": (0, 1, 2)}
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def layer(n: int, length: int) -> np.ndarray:
    """Return the phase-shifted rows of one solved-page layer stream, indexed 0 to 2, for a length."""
    i = np.arange(length)
    if n == 0:
        return D[(np.arange(8)[:, None] + i) % 8]
    if n == 1:
        return F[(np.arange(13)[:, None] + i) % 13]
    return np.lib.stride_tricks.sliding_window_view(PHI[: PHASES + length - 1], length)


def keys(ls: tuple[int, ...], signs: tuple[int, ...], length: int) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return every sign-weighted sum of the chosen layers over all phases, mod 29, and the shape."""
    mats = [s * layer(n=n, length=length) for n, s in zip(ls, signs, strict=True)]
    shape = tuple(m.shape[0] for m in mats)
    k = mats[0]
    for m in mats[1:]:
        k = (k[..., None, :] + m.reshape((1,) * (k.ndim - 1) + m.shape)).reshape(-1, length)
    return k % lp.N, shape


def full(ls: tuple[int, ...], signs: tuple[int, ...], idx: tuple[int, ...], length: int) -> np.ndarray:
    """Return the one sum-of-layers key for the given signs and phase indices, mod 29."""
    return sum(s * layer(n=n, length=length)[j] for n, s, j in zip(ls, signs, idx, strict=True)) % lp.N


def search(c: list[int], model: lp.NGram, only: str | None = None) -> dict[str, tuple[float, str]]:
    """Prefilter each layer set on the first runes, then decrypt the best and return the best per set."""
    out = {}
    for name, ls in SETS.items():
        if only and name != only:
            continue
        best = (-99.0, "")
        for signs in itertools.product((1, -1), repeat=len(ls)):
            k, shape = keys(ls=ls, signs=signs, length=PRE)
            for atbash in (False, True):
                c2 = [(28 - x) % lp.N for x in c] if atbash else list(c)
                sign = -1 if atbash else 1
                pre = model.score_batch((np.array(c2[:PRE])[None, :] - sign * k) % lp.N)
                for j in np.argpartition(-pre, TOP)[:TOP]:
                    idx = np.unravel_index(int(j), shape)
                    kk = full(ls=ls, signs=signs, idx=tuple(int(x) for x in idx), length=len(c) + 400)
                    sc, p = decrypt(c2, k=kk, off=0, sign=sign, model=model)
                    if sc > best[0]:
                        best = (
                            sc,
                            f"signs {signs} phases {tuple(int(x) for x in idx)} atbash {atbash} :: {lp.latin(p[:30])}",
                        )
        out[name] = best
    return out


def _work(item: tuple[int, list[int], list[int]]) -> list[tuple]:
    i, c, cn = item
    real, null = search(c=c, model=d2.MODEL), search(c=cn, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Plant a control on the summed layers, then search every head and report against it."""
    k = full(ls=(0, 1, 2), signs=(1, 1, 1), idx=(3, 5, 400), length=d2.HEAD + 400)
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), model=HELD, only="D+F+phi")["D+F+phi"][0]
    print(f"python {sys.version.split()[0]}; control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, d2.CIPHERS) for r in rs]
    k1.report(label=f"#276 stacked solved-page keys, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
