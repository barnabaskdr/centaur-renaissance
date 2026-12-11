"""Round #352: #334's model-free skip decrypts under φ(p_n), p_n and the primers scored by the best mean rune column
IoC over periods 2 to 30, beside permuted copies and a DIVINITY-Vigenère plant under φ(p_n) at offset 1,234.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.inner_key_column_ioc
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.keysearch.skip_decrypt_scoring.skip_decrypt_head_scan import OFFSETS, scan

PERIODS = range(2, 31)


def columns(x: np.ndarray) -> float:
    """Return the best mean column IoC over the periods, scaled by the alphabet size."""
    best = 0.0
    for p in PERIODS:
        v = []
        for j in range(p):
            c = np.bincount(x[j::p], minlength=lp.N)
            m = c.sum()
            v.append((c * (c - 1)).sum() / (m * (m - 1)))
        best = max(best, float(np.mean(v)) * lp.N)
    return best


def stat(c: list[int], k: np.ndarray) -> tuple[float, int]:
    """Return the highest column IoC over a key's decrypts, and its offset."""
    _, dec = scan(c=c, k=k)
    vals = [columns(x=np.asarray(row)) for row in dec]
    t = int(np.argmax(vals))
    return vals[t], t


def _work(item: tuple[int, list[int], list[int], str]) -> tuple:
    i, c, cn, name = item
    k = keys()[name]
    (rv, rt), (nv, _) = stat(c=c, k=k), stat(c=cn, k=k)
    return rv, nv, name, i, f"sign {'+-'[rt // OFFSETS]} offset {rt % OFFSETS}"


def plant() -> list[int]:
    """Return segment 4's head under a DIVINITY inner key and φ(p_n) at offset 1,234."""
    word = runes("DIVINITY")
    p = [r for w in lp.plain_segments()[3] for r in w][: d2.HEAD]
    inner = [(x + word[j % len(word)]) % lp.N for j, x in enumerate(p)]
    return k1.encipher(plain=inner, k=keys()["phi(p_n)"], off=1234)


def main() -> None:
    """Gate on the plant, then score every segment, stream and permuted copy against the line."""
    pv, pt = stat(c=plant(), k=keys()["phi(p_n)"])
    ok = pt == 1234
    print(f"python {sys.version.split()[0]}; plant {pv:.3f} at index {pt}; gate {ok}", flush=True)
    items = [(i, list(c), list(cn), name) for i, c, cn in d2.CIPHERS for name in keys()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, items))
    nmax = max(r[1] for r in rows)
    line = (nmax + pv) / 2
    hits = [r for r in rows if r[0] > nmax and r[0] >= line]
    print(f"#352 null pool max {nmax:.3f}; line {line:.3f}; real max {max(r[0] for r in rows):.3f}; hits {len(hits)}")
    for r in sorted(rows, reverse=True)[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
