"""Round #365: the share of planted skip keys that #304's fixed 30-rune prefilter and #364's 60-rune beam prefilter
each carry through to a decode, on φ(p_n) at 5,000 offsets, per head, so the eight-head no-hits can be read.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.prefilter_skip_power
"""

import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.grid_and_square_ciphers.keyword_ordered_grid import PRE_WIDTH, PREFIX, prescan
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN, PRE, TOP
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys

PLANTS, LENGTH, LINE = 100, 200, -4.50


def tables() -> tuple[np.ndarray, np.ndarray]:
    """Return the addition and subtraction lookup tables mod 29."""
    grid = np.add.outer(np.arange(lp.N), np.arange(lp.N)) % lp.N
    inv = np.full((lp.N, lp.N, 2), -1, dtype=np.int64)
    inv[:, :, 0] = (np.arange(lp.N)[:, None] - np.arange(lp.N)[None, :]) % lp.N
    return grid.astype(np.int64), inv


def fixed(c: list[int], k: np.ndarray) -> np.ndarray:
    """Return the fixed 30-rune prefilter scores for every offset."""
    win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE - 1], PRE)
    return HELD.score_batch((np.array(c[:PRE])[None, :] - win) % lp.N)


def beam(c: list[int], k: np.ndarray, grid: np.ndarray, inv: np.ndarray) -> np.ndarray:
    """Return the beam prefilter scores for every offset."""
    lt, lu = np.asarray(HELD.lt, dtype=np.float64), np.asarray(HELD.lu, dtype=np.float64)
    return prescan(
        np.array(c[:PREFIX], dtype=np.int64), k=k, offsets=OFFSETS, out=grid, inv=inv, lt=lt, lu=lu, width=PRE_WIDTH
    )


def found(c: list[int], k: np.ndarray, pre: np.ndarray, true: int) -> bool:
    """Whether the true offset, or the one after, reaches the line among the prefilter's top list."""
    top = np.argsort(-pre)[:TOP]
    return any(abs(int(j) - true) <= 1 and decrypt(c, k=k[int(j) :], off=0, sign=1, model=HELD)[0] >= LINE for j in top)


def main() -> None:
    """Plant skipping keys, then report each prefilter's share carried through to a decode."""
    rng = np.random.default_rng(365)
    k = np.asarray(keys()["phi(p_n)"], dtype=np.int64)
    grid, inv = tables()
    text = PLAIN[3]
    print(f"python {sys.version.split()[0]}; {PLANTS} plants of {LENGTH} runes from {len(text)}", flush=True)
    plants = []
    for _ in range(PLANTS):
        s, o = int(rng.integers(0, len(text) - LENGTH)), int(rng.integers(0, OFFSETS))
        plants.append((k1.encipher(plain=text[s : s + LENGTH], k=k[o:], off=0), o))
    truth = [decrypt(c, k=k[o:], off=0, sign=1, model=HELD)[0] >= LINE for c, o in plants]
    print(f"decoder at the true offset reaches the line: {sum(truth)} of {PLANTS}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    a = [found(c, k, fixed(c, k), o) for c, o in plants]
    b = [found(c, k, beam(c, k, grid, inv), o) for c, o in plants]
    print(f"#365 fixed 30-rune prefilter: {sum(a)} of {PLANTS}; 60-rune beam: {sum(b)} of {PLANTS}", flush=True)
    for name, x in (("fixed", a), ("beam", b)):
        s = sum(x) / PLANTS
        print(f"   {name}: pooled over eight heads, if all eight share the key, {1 - (1 - s) ** 8:.4f}", flush=True)


if __name__ == "__main__":
    main()
