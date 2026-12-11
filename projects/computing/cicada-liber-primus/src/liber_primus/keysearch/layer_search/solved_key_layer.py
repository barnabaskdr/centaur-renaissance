"""Roadmap #142: a solved-key layer (FIRFUMFERENFE or DIVINITY, repeating in key-index space) over a held text key,
under #129's skip rule and F interrupter, against the unsolved pages' fingerprint (#006.1's ten statistics on 200
English windows). A layer failing a statistic the text key alone passes is bounded out.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.layer_search.solved_key_layer
"""

import os
import sys

import numpy as np

from liber_primus.bounds.other_ciphers import primitive_compositions as e1
from liber_primus.core import gematria as lp
from liber_primus.keysearch.book_codes_and_word_keys import tiered_book_codes as r77
from liber_primus.keysearch.per_word_shift import word_marginal_scorer as r95
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

Q, TEXT = 0.81, "Emerson, Self-Reliance"
# SEARCHED=1: the key the searches assume, the prime transform plus a per-word shift from the primes stream
SEARCHED = os.environ.get("SEARCHED") == "1"
LAYERS = ("none", "FIRFUMFERENFE", "DIVINITY")


def encipher(
    p: np.ndarray, *, starts: np.ndarray, k: np.ndarray, layer: np.ndarray, shift: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Encipher one plaintext window: c = p + key + layer + word shift, F left in clear, skips on would-be doublets."""
    c = np.empty_like(p)
    word = np.cumsum(starts) + int(rng.integers(1_000))
    j = int(rng.integers(len(k) - 3 * len(p)))
    phase = int(rng.integers(len(layer)))
    for t, r in enumerate(p):
        if r == lp.F:
            c[t] = lp.F
            continue
        x = (r + k[j] + layer[(j + phase) % len(layer)] + shift[word[t]]) % lp.N
        while t and x == c[t - 1] and rng.random() < Q:
            j += 1
            x = (r + k[j] + layer[(j + phase) % len(layer)] + shift[word[t]]) % lp.N
        c[t] = x
        j += 1
    return c


def main() -> None:
    """Encipher English windows under each layer and list statistics outside the observed range."""
    rng = np.random.default_rng(142)
    segs = lp.segments()
    obs_c = [np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED]
    obs_st = [np.concatenate([[True] + [False] * (len(w) - 1) for w in segs[i][0]]).astype(bool) for i in lp.UNSOLVED]
    obs = {k: float(v[0]) for k, v in e1.fingerprint(c=[s[None, :] for s in obs_c], starts=obs_st).items()}
    plain, sts = e1.english_windows(lengths=[len(s) for s in obs_c], rng=rng)
    transform = "prime" if SEARCHED else "rune"
    k = np.asarray(k1.transforms(ws=r77.tiers()[0][TEXT])[transform], dtype=np.int64)
    shift = np.asarray(r95.streams()["primes"], dtype=np.int64) if SEARCHED else np.zeros(20_000, dtype=np.int64)
    print(f"python {sys.version.split()[0]}; key {TEXT} :: {transform}, word shift {SEARCHED}; windows {e1.TEXTS}")
    for name in LAYERS:
        layer = np.zeros(1, dtype=np.int64) if name == "none" else e1.key_array(name=name, n=len(name))
        c = [
            np.stack([encipher(p=row, starts=st, k=k, layer=layer, shift=shift, rng=rng) for row in p])
            for p, st in zip(plain, sts, strict=True)
        ]
        fp = e1.fingerprint(c=c, starts=sts)
        bad = []
        for stat in fp:
            if stat == "pairs":
                continue
            lo, hi = np.percentile(fp[stat], [2.5, 97.5])
            inside = lo <= obs[stat] <= hi
            bad += [] if inside else [stat]
            print(
                f"   {name:13s} {stat:28s} observed {obs[stat]:8.4f} range {lo:8.4f}–{hi:8.4f}",
                "" if inside else "OUT",
            )
        print(f"{name}: fails {bad or 'none'}", flush=True)


if __name__ == "__main__":
    main()
