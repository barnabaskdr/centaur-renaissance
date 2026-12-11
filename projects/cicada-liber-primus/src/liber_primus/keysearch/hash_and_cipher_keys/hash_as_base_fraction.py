"""Round #565: page 56's hash as a base-29 fraction, H / 2^512 and H / (2^512 - 1), big- and little-endian, its first
66,136 fractional digits read forwards or reversed, as a running key. #006.4's prefilter and skip beam over offsets
up to 64 KiB, both signs, on 200-rune heads. Stages: control, real (needs the rules).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.hash_as_base_fraction
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.artefact_keys.byte_files_as_integers import digits
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N = lp.N
K = e4.SPAN + 3 * d2.HEAD


def fraction(x: int, *, d: int) -> list[int]:
    """The first K base-29 digits of x / d below 1: floor(x 29^K / d) written with K digits."""
    return digits(x * N**K // d, K)


def streams() -> dict[str, np.ndarray]:
    """Return the base-29 fraction digit streams of the hash, forwards and reversed."""
    out = {}
    for order in ("big", "little"):
        x = int.from_bytes(k1.DWH, order)
        for dname, d in (("2^512", 1 << 512), ("2^512 - 1", (1 << 512) - 1)):
            f = np.array(fraction(x, d=d))
            out[f"H {order}-endian / {dname}, forwards"] = f
            out[f"H {order}-endian / {dname}, reversed"] = f[::-1].copy()
    return out


def work(job: tuple[str, np.ndarray]) -> list[tuple]:
    """Return the scores of one fraction stream on every head and its permuted copy."""
    name, k = job
    out = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c, k, d2.MODEL)
        null, _ = e4.search(cn, k, d2.MODEL)
        out.append((real, null, name, i, desc))
    return out


def main() -> None:
    """Check the fraction digits, then run the control and, at the real stage, every stream."""
    stage = os.environ["STAGE"]
    x, d = 12345, 1 << 20
    ref, r = [], x
    for _ in range(40):
        r *= N
        ref.append(r // d)
        r %= d
    print(f"digit check against long division: {digits(x * N**40 // d, 40) == ref}", flush=True)
    ks = streams()
    print(f"streams {len(ks)}; length {K}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name, off in (("H big-endian / 2^512, forwards", 40), ("H little-endian / 2^512 - 1, reversed", 40000)):
        k = ks[name]
        c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=k, off=off)
        sc, desc = e4.search(c, k, held)
        print(f"control {name} at offset {off}: {sc:.3f} ({desc[:24]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("565")
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for rs in pool.map(work, list(ks.items())) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
