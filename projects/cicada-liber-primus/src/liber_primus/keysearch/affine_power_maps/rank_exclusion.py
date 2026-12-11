"""Round #399: rank exclusion after Goldman's DNA code: a 28-symbol plaintext, v = p + k mod 28, c the v-th rune with
the previous cipher rune removed. Every folded rune under the named streams mod 28, on the eight heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.rank_exclusion
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, OFFSETS, PLAIN

HEAD, BYPASS, M = 200, 0.2, 28
P = np.array(lp.primes(OFFSETS + HEAD + 1), dtype=np.int64)


def keys() -> dict[str, np.ndarray]:
    """Return the named key streams reduced mod 28."""
    out = {"phi(p_n)": (P - 1) % M, "p_n": P % M}
    for w in k1.PRIMERS:
        r = runes(w)
        out[w] = (np.array(r * (len(P) // len(r) + 1), dtype=np.int64)[: len(P)]) % M
    return out


def values(c: np.ndarray) -> np.ndarray:
    """v from the cipher: one down where the rune sits above its predecessor, doublets literal."""
    v = c.copy()
    v[1:] -= c[1:] > c[:-1]
    return v


def fold(p: list[int], f: int) -> np.ndarray:
    """Fold a plaintext to 28 symbols by merging one rune into its neighbour."""
    a = np.array(p, dtype=np.int64)
    a[a == f] = (f + 1) % lp.N
    return a - (a > f)


def unfold(a: np.ndarray, *, f: int) -> np.ndarray:
    """Return folded symbols to rune values."""
    return a + (a >= f)


def encipher(plain: list[int], *, k: np.ndarray, off: int, f: int, rng: np.random.Generator) -> list[int]:
    """Encipher a folded plaintext by rank exclusion of the previous cipher rune."""
    out: list[int] = []
    for i, p in enumerate(fold(plain, f)):
        v = int(p + k[off + i]) % M
        if out and rng.random() >= BYPASS:
            v += v >= out[-1]
        out.append(v)
    return out


def search(c: list[int], ks: dict, model: lp.NGram, names: list[str] | None = None) -> dict[str, tuple[float, str]]:
    """Search each stream and sign against a ciphertext and return the best score and text."""
    v = values(np.array(c))
    out = {}
    for name, k in ks.items():
        if names and name not in names:
            continue
        win = np.lib.stride_tricks.sliding_window_view(k, len(c))[:OFFSETS]
        for sign in (1, -1):
            best = (-99.0, "")
            for f in range(lp.N):
                plain = unfold((v[None, :] - sign * win) % M, f=f)
                sc = model.score_batch(plain)
                j = int(np.argmax(sc))
                if sc[j] > best[0]:
                    best = (float(sc[j]), f"fold {f} offset {j} :: {lp.latin(list(plain[j][:30]))}")
            out[f"{name} {sign:+d}"] = best
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c, ks, d2.MODEL), search(cn, ks, d2.MODEL)
    return [(real[n][0], null[n][0], n, i, real[n][1]) for n in real]


def main() -> None:
    """Run the planted controls and the rank-exclusion search on the heads."""
    ks = keys()
    rng = np.random.default_rng(399)
    print(f"python {sys.version.split()[0]}; streams {len(ks)}", flush=True)
    runs = []
    for _ in range(10):
        s, off, f = int(rng.integers(0, len(PLAIN[3]) - HEAD)), int(rng.integers(0, 4000)), int(rng.integers(lp.N))
        plant = encipher(PLAIN[3][s : s + HEAD], k=ks["phi(p_n)"], off=off, f=f, rng=rng)
        runs.append(search(plant, ks, HELD, ["phi(p_n)"])["phi(p_n) +1"][0])
    print(f"controls {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#399 rank exclusion ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
