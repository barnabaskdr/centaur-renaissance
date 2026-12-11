"""Round #484: a book as the key by moving-window sum, k_i the sum of w consecutive runes, w 3 to 13, its running total
or double sum. One text at fixed lags, so it flattens the key as #415's stacks do with no second text to find.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.moving_window_sum
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

N, WIDTHS = lp.N, range(3, 14)
SOLVED = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=N) / sum(map(len, PLAIN))


def streams() -> dict[str, np.ndarray]:
    """Return the moving-window, running-total and double sums of each book rune stream."""
    out = {}
    for name, k in k1.text_streams().items():
        if name.endswith(" :: rune") and "reversed" not in name and len(k) >= SIZE + WIDTHS[-1]:
            title, v = name.removesuffix(" :: rune")[:24], np.array(k[: SIZE + WIDTHS[-1]], dtype=np.int64)
            for w in WIDTHS:
                out[f"{title}, window {w}"] = np.convolve(v, np.ones(w, dtype=np.int64), "valid")[:SIZE] % N
            out[f"{title}, running total"] = np.cumsum(v)[:SIZE] % N
            out[f"{title}, double sum"] = np.cumsum(np.cumsum(v) % N)[:SIZE] % N
    return out


def cipher_ioc(k: np.ndarray) -> float:
    """Return the IoC a key stream gives to enciphered solved text."""
    key = np.bincount(k, minlength=N) / len(k)
    c = np.array([SOLVED[(i - np.arange(N)) % N] @ key for i in range(N)])
    return float(N * c @ c)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Screen the streams by cipher IoC and search the heads and nulls."""
    ks = streams()
    print(f"streams {len(ks)}", flush=True)
    rng = np.random.default_rng(484)
    best = -99.0
    for name, k in ks.items():
        runs = []
        for _ in range(3):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        r = sorted(round(x, 3) for x in runs)
        reach = sum(x >= -4.5 for x in r)
        print(f"controls {name}, cipher ioc {cipher_ioc(k):.4f}: {reach}, {r[0]}, {r[-1]}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#484 book by moving-window sum ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
