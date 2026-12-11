"""Round #345: #334's model-free skip decrypts under φ(p_n), p_n and the primers scored by their share of the seven
two-letter runes (lowest wins), beside permuted copies and #344's CICADA-Vigenère Latin plant.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.skip_decrypt_scoring.digraph_share_scoring
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys, plant
from liber_primus.keysearch.skip_decrypt_scoring.skip_decrypt_head_scan import OFFSETS, scan

TWO = np.array([len(s) > 1 for s in lp.LATIN])


def stat(c: list[int], k: np.ndarray) -> tuple[float, int]:
    """Return the lowest two-letter rune share over a key's decrypts, and its offset."""
    _, dec = scan(c=c, k=k)
    share = TWO[dec].mean(axis=1)
    t = int(np.argmin(share))
    return float(share[t]), t


def _work(item: tuple[int, list[int], list[int], str]) -> tuple:
    i, c, cn, name = item
    k = keys()[name]
    (rv, rt), (nv, _) = stat(c=c, k=k), stat(c=cn, k=k)
    return rv, nv, name, i, f"sign {'+-'[rt // OFFSETS]} offset {rt % OFFSETS}"


def main() -> None:
    """Gate on the plant, then score every segment, stream and permuted copy against the line."""
    pc = plant()
    pv, pt = stat(c=pc, k=keys()["phi(p_n)"])
    ok = pt == 1234
    print(f"python {sys.version.split()[0]}; plant min share {pv:.3f} at index {pt}; gate {ok}", flush=True)
    items = [(i, list(c), list(cn), name) for i, c, cn in d2.CIPHERS for name in keys()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, items))
    nmin = min(r[1] for r in rows)
    line = (nmin + pv) / 2
    hits = [r for r in rows if r[0] < nmin and r[0] <= line]
    print(f"#345 null pool min {nmin:.3f}; line {line:.3f}; real min {min(r[0] for r in rows):.3f}; hits {len(hits)}")
    for r in sorted(rows)[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) {r[2]} segment {r[3]} {r[4]}")


if __name__ == "__main__":
    main()
