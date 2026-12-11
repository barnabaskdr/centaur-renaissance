"""Round #432: φ(p_n), p_n and the primers with every zero key term deleted, which also forces c_i != p_i outside the
skip, through #304's skip search; the page-56 check is printed first.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.doublet_rules.zero_key_deletion
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, PLAIN, search
from liber_primus.keysearch.skip_decrypt_scoring.latin_letter_skip_decrypts import keys


def streams() -> dict[str, np.ndarray]:
    """Return each key stream with its zero terms deleted."""
    return {name: k[k != 0] for name, k in keys().items()}


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def page56() -> None:
    """Print the best page-56 decrypt with zero key terms kept and deleted."""
    c = [r for w in lp.segments()[16][0] for r in w]
    phi = [p - 1 for p in lp.primes(400)]
    for name, k in (("kept", phi), ("deleted", [x for x in phi if x % lp.N])):
        best = max(
            (lp.decrypt(c, sign=1, shift=0, key=[x % lp.N for x in k], interrupt={at}) for at in range(len(c))),
            key=lambda p: HELD.score(p),
        )
        print(f"page 56, zero terms {name}: {HELD.score(best):.3f} {lp.latin(best)}", flush=True)


def main() -> None:
    """Run the page-56 check and controls, then the zero-deleted streams on the heads and copies."""
    ks = streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    page56()
    rng = np.random.default_rng(432)
    best = -99.0
    for name in ("phi(p_n)", "p_n", "FIRFUMFERENFE"):
        k, runs = ks[name], []
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, min(4000, len(k) - NEED)))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#432 zero key terms deleted ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
