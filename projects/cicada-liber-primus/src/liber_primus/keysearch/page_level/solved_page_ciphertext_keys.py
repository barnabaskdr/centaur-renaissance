"""Roadmap #070.2: the solved pages' ciphertext, in book order, as #008.2 keystreams under the skip rule, searched on
the unsolved heads against the difference-permuted null with #008.2's planted control.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.solved_page_ciphertext_keys
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

SOLVED = (0, 1, 2, 3, 4, 5, 6, 16, 17)


def streams() -> dict:
    """Return the seven #008.2 transforms of the solved ciphertext, forwards and reversed."""
    segs = lp.segments()
    ws = [w for i in SOLVED for w in segs[i][0]]
    out = {}
    for direction, w in (("", ws), (" reversed", [x[::-1] for x in ws[::-1]])):
        for t, k in k1.transforms(ws=w).items():
            out[f"solved ciphertext{direction} :: {t}"] = k.astype(int)
    return out


def main() -> None:
    """Search the solved ciphertext streams on every unsolved head and report against the K2 control."""
    ts = streams()
    print(f"python {sys.version.split()[0]}; segments {len(d2.CIPHERS)} (200-rune heads); streams {len(ts)}")
    print(f"   solved ciphertext runes {len(ts['solved ciphertext :: rune'])}")
    ctrl = k1.controls()["K2"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(k1._work_stream, ts.items()) for r in rs]
    k1.report(label="BW2 solved ciphertext as keystreams", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
