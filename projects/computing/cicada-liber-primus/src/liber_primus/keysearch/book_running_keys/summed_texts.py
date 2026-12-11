"""Round #415: the key as the sum of three or four texts from their starts. The predicted IoC per stack comes first: a
stack below four cannot reach the uniform band. Then every subset of #008's texts, skip beam, on the eight heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_running_keys.summed_texts
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

HEAD = d2.HEAD
LENGTH = HEAD + 60


def texts() -> dict[str, np.ndarray]:
    """Return the forward book rune streams of full length."""
    out = {n.removesuffix(" :: rune"): k[:LENGTH] for n, k in k1.text_streams().items() if n.endswith(" :: rune")}
    return {n: k for n, k in out.items() if "reversed" not in n and len(k) == LENGTH}


def search(c: list[int], key: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Return the best decrypt of a head under a summed key over both signs."""
    best = (-99.0, "")
    for sign in (1, -1):
        sc, p = decrypt(c, k=key, off=0, sign=sign, model=model)
        if sc > best[0]:
            best = (float(sc), f"sign {sign:+d} :: {lp.latin(list(p)[:30])}")
    return best


def _work(item: tuple) -> list[tuple]:
    i, c, cn, subsets, ks = item
    rows = []
    for names in subsets:
        key = np.sum([ks[n] for n in names], axis=0) % lp.N
        real, null = search(c, key, d2.MODEL), search(cn, key, d2.MODEL)
        rows.append((real[0], null[0], " + ".join(n[:14] for n in names), i, real[1]))
    return rows


def main() -> None:
    """Print the predicted IoC per stack size, then search every text subset on the heads."""
    p = [r for s in lp.plain_segments() for w in s for r in w]
    fourier = np.fft.fft(np.bincount(p, minlength=lp.N) / len(p))
    for n in range(2, 7):
        print(
            f"stack {n} (plaintext + {n - 1} texts): predicted ioc {1 + float((abs(fourier[1:]) ** (2 * n)).sum()):.4f}"
        )
    ks = texts()
    subsets = [s for r in (3, 4) for s in itertools.combinations(ks, r)]
    print(f"python {sys.version.split()[0]}; texts {list(ks)}; subsets {len(subsets)}", flush=True)
    print(f"searches {8 * len(subsets)}, both signs each", flush=True)
    rng = np.random.default_rng(415)
    runs = []
    for _a in range(10):
        names = subsets[int(rng.integers(len(subsets)))]
        s = int(rng.integers(0, len(PLAIN[3]) - HEAD))
        key = np.sum([ks[n] for n in names], axis=0) % lp.N
        plant = k1.encipher(plain=PLAIN[3][s : s + HEAD], k=key, off=0)
        runs.append(search(plant, key, HELD)[0])
    print(f"controls {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    n = len(subsets) // 8 + 1
    chunks = [subsets[j : j + n] for j in range(0, len(subsets), n)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [(i, c, cn, ch, ks) for i, c, cn in d2.CIPHERS for ch in chunks]
        rows = [r for part in pool.map(_work, jobs) for r in part]
    k1.report(label=f"#415 summed texts ({len(rows)} subset-heads)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    main()
