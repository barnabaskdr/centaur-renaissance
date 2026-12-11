"""Round #409: an XOR chain on 5-bit indices, c_i = c_(i-1) xor s_i, s_i a code of the plaintext rune, values past 28
walked at random. The step c_i xor c_(i-1) keeps the plaintext rune frequencies; difference-permuted copies do not.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.xor_chain
"""

import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import TEXTS, units

NULLS, PLANTS, PLANT_NULLS = 200, 10, 20


def hist(segs: list[np.ndarray]) -> np.ndarray:
    """Return the histogram of xor steps between consecutive 5-bit indices across segments."""
    return np.bincount(np.concatenate([s[1:] ^ s[:-1] for s in segs]), minlength=32).astype(float)


def spread(h: np.ndarray, base: np.ndarray) -> float:
    """Return the chi-squared spread of histogram h about the base histogram."""
    return float(((h - base) ** 2 / base).sum())


def test(segs: list[np.ndarray], n: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Chi-square of the step histogram about the permuted copies' mean, and z against the copies' own values."""
    copies = np.array([hist([np.array(dshuffle(s, rng=rng)) for s in segs]) for _ in range(n)])
    base = copies.mean(axis=0) + 1e-9
    ns = np.array([spread(h, base) for h in copies])
    v = spread(hist(segs), base)
    return v, float(ns.max()), float((v - ns.mean()) / ns.std(ddof=1))


def plant(rng: np.random.Generator) -> list[np.ndarray]:
    """The chain over the solved text; a rune's code is random and non-zero, and a value past 28 is redrawn."""
    code = rng.permutation(np.arange(1, 32))[: lp.N]
    out = []
    for seg in PLAIN:
        c = [int(rng.integers(lp.N))]
        for p in seg:
            v = c[-1] ^ int(code[p])
            c.append(v if v < lp.N else int(rng.integers(lp.N)))
        out.append(np.array(c))
    return out


def main() -> None:
    """Run planted XOR-chain controls, then test the real unsolved segments against the null."""
    rng = np.random.default_rng(409)
    for a in range(PLANTS):
        v, top, z = test(plant(rng), PLANT_NULLS, rng)
        print(f"control {a}: chi {v:.1f} null max {top:.1f} z {z:.1f}", flush=True)
    print(f"python {sys.version.split()[0]}; steps {int(hist([np.array(s) for s in PLAIN]).sum())}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    real = [np.array(units(TEXTS[i])[0]) for i in lp.UNSOLVED]
    v, top, z = test(real, NULLS, rng)
    h = hist(real).astype(int)
    print(f"real chi {v:.1f}; null max {top:.1f}; z {z:.2f}", flush=True)
    print(f"step counts {h.tolist()}", flush=True)


if __name__ == "__main__":
    main()
