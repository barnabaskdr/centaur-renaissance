"""Round #353: #352's decrypts with each period's mean rune column IoC (periods 2 to 30) z-scored over the same
ciphertext's 10,000 decrypts, the maximum z beside permuted copies and #352's DIVINITY plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.inner_key_zscore
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.skip_decrypt_scoring.inner_key_column_ioc import PERIODS, plant
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys
from liber_primus.keysearch.skip_decrypt_scoring.skip_decrypt_head_scan import OFFSETS, scan


def iocs(dec: np.ndarray) -> np.ndarray:
    """Return each decrypt's mean column IoC at every period."""
    hot = (dec[:, :, None] == np.arange(lp.N)).astype(np.int16)
    out = np.zeros((len(dec), len(PERIODS)))
    for n, p in enumerate(PERIODS):
        for j in range(p):
            c = hot[:, j::p, :].sum(axis=1)
            m = c.sum(axis=1)
            out[:, n] += (c * (c - 1)).sum(axis=1) / (m * (m - 1)) / p
    return out


def stat(c: list[int], k: np.ndarray) -> tuple[float, int, int]:
    """Return the highest z-score over decrypts and periods, with its offset and period."""
    _, dec = scan(c=c, k=k)
    v = iocs(dec=np.asarray(dec))
    z = (v - v.mean(axis=0)) / v.std(axis=0)
    t, n = np.unravel_index(int(np.argmax(z)), z.shape)
    return float(z[t, n]), int(t), PERIODS[n]


def _work(item: tuple[int, list[int], list[int], str]) -> tuple:
    i, c, cn, name = item
    k = keys()[name]
    (rv, rt, rp), (nv, _, _) = stat(c=c, k=k), stat(c=cn, k=k)
    return rv, nv, name, i, f"sign {'+-'[rt // OFFSETS]} offset {rt % OFFSETS} period {rp}"


def main() -> None:
    """Gate on the plant, then score every segment, stream and permuted copy against the line."""
    pv, pt, pp = stat(c=plant(), k=keys()["phi(p_n)"])
    ok = pt == 1234
    print(f"python {sys.version.split()[0]}; plant z {pv:.2f} at index {pt} period {pp}; gate {ok}", flush=True)
    items = [(i, list(c), list(cn), name) for i, c, cn in d2.CIPHERS for name in keys()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, items))
    nmax = max(r[1] for r in rows)
    line = (nmax + pv) / 2
    hits = [r for r in rows if r[0] > nmax and r[0] >= line]
    print(f"#353 null pool max {nmax:.2f}; line {line:.2f}; real max {max(r[0] for r in rows):.2f}; hits {len(hits)}")
    for r in sorted(rows, reverse=True)[:5]:
        print(f"   {r[0]:.2f} (null {r[1]:.2f}) {r[2]} segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
