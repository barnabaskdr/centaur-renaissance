"""Round #557: a multiplicative lagged-Fibonacci key over the non-zero runes, k_n = k_(n-j) * k_(n-l) mod 29, primed by
#004.2's in-book phrases as runes (#140's cw spelling, F dropped, cycled to l), for seven lag pairs, with #004.2's
skip beam over offsets 0-31 on the eight heads. Stages: control, real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.algebraic_generators.multiplicative_lagged_fibonacci
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.hash_and_cipher_keys.rc_four_over_rune_state import phrases
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
LAGS = ((1, 2), (2, 5), (3, 7), (7, 10), (5, 17), (24, 55), (31, 63))
NKEY = d2.OFFSETS + 2 * d2.HEAD + 8


def mlfg(primer: list[int], *, a: int, b: int, n: int) -> list[int]:
    """Return the multiplicative lagged-Fibonacci stream mod 29 from a primer and lag pair."""
    k = [primer[i % len(primer)] for i in range(b)]
    while len(k) < b + n:
        k.append(k[-a] * k[-b] % N)
    return k[b:]


def keys(runes: list[int]) -> list[tuple[str, list[int]]]:
    """Return the named key streams for every lag pair from a primer."""
    primer = [r for r in runes if r]
    return [(f"lags ({a}, {b})", mlfg(primer, a=a, b=b, n=NKEY)) for a, b in LAGS] if primer else []


def work(job: tuple[str, list[int]]) -> list[tuple]:
    """Search every head with the keys of one primer phrase and return the best scores."""
    phrase, runes = job
    out = []
    for kname, k in keys(runes):
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, phrase[:40], kname, i, desc))
    return out


def main() -> None:
    """Print the primer and lag counts, run the control and, at the real stage, the search."""
    stage = os.environ["STAGE"]
    ph = {t: f["runes"] for t, f in phrases().items()}
    sample = np.array(mlfg([3, 1, 4, 1, 5, 9, 2, 6], a=24, b=55, n=20000))
    print(f"primers {len(ph)}; lag pairs {len(LAGS)}; (24, 55) output IoC {lp.ioc(sample):.4f}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name in ("lags (5, 17)", "lags (24, 55)"):
        k = dict(keys(ph["divinity"]))[name]
        c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=np.array(k), off=9)
        sc, desc = d2.best_over(c, k=k, model=held)
        print(f"control divinity {name} at offset 9: {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("557")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(ph.items()), chunksize=4) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[4]} {r[2]!r} {r[3]} {r[5]}", flush=True)


if __name__ == "__main__":
    main()
