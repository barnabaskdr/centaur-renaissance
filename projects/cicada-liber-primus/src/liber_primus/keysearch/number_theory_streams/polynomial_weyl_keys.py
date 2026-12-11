"""Round #566: polynomial Weyl keys k_n = floor(29 frac(theta n^d)), theta the golden ratio, its inverse, pi, e, sqrt
2, 3 or 5, d 1 to 5, n from 0 or 1, and the integer forms ((A n^d mod 2^w) 29) >> w with Knuth's golden A at w 32
and 64. #006.4's prefilter and skip beam to 64 KiB, both signs, on 200-rune heads. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.polynomial_weyl_keys
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, P = lp.N, 160
K = e4.SPAN + 3 * d2.HEAD
ONE = 10**P
GOLDEN = {32: 2654435769, 64: 0x9E3779B97F4A7C15}


def _arctan_inv(x: int) -> int:
    total, term, k, sign = 0, ONE // x, 1, 1
    while term:
        total += sign * (term // k)
        term //= x * x
        k, sign = k + 2, -sign
    return total


def constants() -> dict[str, int]:
    """Each constant times 10^P, from integer square roots, Machin's formula and the series for e."""
    r5 = math.isqrt(5 * ONE * ONE)
    e, term, k = 0, ONE, 0
    while term:
        e, k = e + term, k + 1
        term //= k
    return {
        "golden ratio": (ONE + r5) // 2,
        "1/golden ratio": (r5 - ONE) // 2,
        "pi": 4 * (4 * _arctan_inv(5) - _arctan_inv(239)),
        "e": e,
        "sqrt 2": math.isqrt(2 * ONE * ONE),
        "sqrt 3": math.isqrt(3 * ONE * ONE),
        "sqrt 5": r5,
    }


def streams() -> dict[str, np.ndarray]:
    """Return the real-valued and golden-integer Weyl key streams for d 1 to 5, from n 0 or 1."""
    out = {}
    for name, t in constants().items():
        for d in range(1, 6):
            k = np.array([(t * n**d % ONE) * N // ONE for n in range(K + 1)])
            out[f"{name}, d {d}, n from 0"] = k[:-1]
            out[f"{name}, d {d}, n from 1"] = k[1:].copy()
    for w, a in GOLDEN.items():
        for d in range(1, 6):
            k = np.array([(a * n**d % (1 << w)) * N >> w for n in range(K + 1)])
            out[f"golden integer {w}-bit, d {d}, n from 0"] = k[:-1]
            out[f"golden integer {w}-bit, d {d}, n from 1"] = k[1:].copy()
    return out


def work(job: tuple[str, np.ndarray]) -> list[tuple]:
    """Search one key on every head and its permuted copy and return the real and null rows."""
    name, k = job
    out = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c, k, d2.MODEL)
        null, _ = e4.search(cn, k, d2.MODEL)
        out.append((real, null, name, i, desc))
    return out


def main() -> None:
    """Check the constants, run the two controls and, at the real stage, search every key."""
    stage = os.environ["STAGE"]
    c = constants()
    ok = all(abs(c[n] / ONE - v) < 1e-12 for n, v in (("pi", math.pi), ("e", math.e), ("sqrt 2", math.sqrt(2))))
    print(f"constants match math to 1e-12: {ok}", flush=True)
    ks = streams()
    print(f"streams {len(ks)}; length {K}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name, off in (("golden ratio, d 3, n from 1", 40), ("golden integer 32-bit, d 5, n from 0", 40000)):
        k = ks[name]
        ct = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=k, off=off)
        sc, desc = e4.search(ct, k, held)
        print(f"control {name} at offset {off}: {sc:.3f} ({desc[:24]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("566")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(ks.items())) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
