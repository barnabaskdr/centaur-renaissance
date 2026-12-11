"""Roadmap #022.3: every affine substitution a·p + b before an additive key, searched with a model of the substituted
plaintext against #008.5's numbers and the #008.3 primers under the skip rule, with round #008's hit rule.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.affine_power_maps.affine_before_additive
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import words
from liber_primus.core import gematria as lp
from liber_primus.keysearch.affine_power_maps.exponentiation_before_additive import PLAIN
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

N = lp.N
MAPS = [(a, b) for a in range(1, N) for b in range(N)]


def relabel(a: int, *, b: int, rows: list[list[int]]) -> lp.NGram:
    """Return the n-gram model of the plaintext after the affine substitution a*r + b."""
    return lp.NGram([[(a * r + b) % N for r in s] for s in rows])


def _work(item: tuple[int, int, dict[str, list[int]]]) -> list[tuple]:
    a, b, keys = item
    m = relabel(a=a, b=b, rows=PLAIN)
    rows = []
    for name, k in keys.items():
        for i, c, cn in d2.CIPHERS:
            real, desc = k1.cyclic_search(c=c, k=k, model=m)
            null, _ = k1.cyclic_search(c=cn, k=k, model=m)
            rows.append((real, null, f"{a}p+{b} | {name}", i, desc))
    return rows


def main() -> None:
    """Search every affine substitution against the number and primer keys with a planted control."""
    keys = dict(k1.number_lists())
    keys |= {w: [r for x in words(w) for r in x] for w in k1.PRIMERS}
    print(f"python {sys.version.split()[0]}; maps {len(MAPS)}; keys {len(keys)}; hit at ≥ {k1.HIT}")
    k5 = keys["KNOW THIS squares summed"]
    ctrl_m = relabel(a=7, b=3, rows=[s for n, s in enumerate(PLAIN) if n != 3])
    p = [(7 * r + 3) % N for r in PLAIN[3][: k1.HEAD]]
    ctrl = k1.cyclic_search(c=k1.encipher(plain=p, k=np.array(k5), off=7), k=k5, model=ctrl_m)[0]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(_work, [(a, b, keys) for a, b in MAPS], chunksize=4) for r in rs]
    k1.report(
        label="AA3 affine maps before K5 and K3 primer keys, skip rule; control 7p+3 under K5", rows=rows, ctrl=ctrl
    )
    real = np.array([r[0] for r in rows])
    null = np.array([r[1] for r in rows])
    print(f"   real above null in {(real > null).mean():.3f} of searches")


if __name__ == "__main__":
    main()
