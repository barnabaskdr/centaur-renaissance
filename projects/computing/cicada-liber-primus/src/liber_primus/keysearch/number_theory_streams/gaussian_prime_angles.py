"""Round #567: Gaussian-prime keys. Each prime p = a^2 + b^2 (p = 2 or 1 mod 4) in order gives its angle in 29 equal
buckets, a, b, a + b or a - b mod 29, under a > b > 0 or a odd, b even; with or without p = 2, with or without the
inert primes q = 3 mod 4 at norm q^2. Skip beam to 64 KiB. Stages: control, real.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.number_theory_streams.gaussian_prime_angles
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

N = lp.N
K = e4.SPAN + 3 * d2.HEAD
LIMIT = 4_000_000


def two_squares(p: int) -> tuple[int, int]:
    """Hermite-Serret: Euclid on (p, x) with x^2 = -1 mod p stops at the first remainder below sqrt p."""
    if p == 2:
        return 1, 1
    x = next(pow(g, (p - 1) // 4, p) for g in range(2, p) if pow(g, (p - 1) // 2, p) == p - 1)
    a, b, r = p, x, math.isqrt(p)
    while b > r:
        a, b = b, a % b
    return b, math.isqrt(p - b * b)


def gaussian(inert: bool) -> list[tuple[int, int, int]]:
    """(norm, a, b) in norm order: split primes p with a^2 + b^2 = p, inert q as (q, 0) at norm q^2."""
    sieve = np.ones(LIMIT, dtype=bool)
    sieve[:2] = False
    for i in range(2, math.isqrt(LIMIT) + 1):
        if sieve[i]:
            sieve[i * i :: i] = False
    out = []
    for p in np.flatnonzero(sieve).tolist():
        if p % 4 != 3:
            a, b = two_squares(p)
            if a * a + b * b != p:
                raise ValueError(f"two squares failed at {p}")
            out.append((p, a, b))
        elif inert and p * p < LIMIT:
            out.append((p * p, p, 0))
    return sorted(out)


def streams() -> dict[str, np.ndarray]:
    """Return the Gaussian-prime angle and coordinate keys for every variant of the rules."""
    out = {}
    for inert in (False, True):
        g = gaussian(inert)
        for two in (False, True):
            rows = [r for r in g if two or r[0] != 2][:K]
            if len(rows) < K:
                raise ValueError(f"only {len(rows)} Gaussian primes below {LIMIT}")
            for form in ("a > b", "a odd"):
                ab = []
                for _, a, b in rows:
                    lo, hi = min(a, b), max(a, b)
                    ab.append((hi, lo) if form == "a > b" else ((a, b) if a % 2 or b == 0 else (b, a)))
                a, b = np.array([x for x, _ in ab]), np.array([y for _, y in ab])
                span = math.pi / 4 if form == "a > b" else math.pi / 2
                vals = {
                    "angle": np.minimum((np.arctan2(b, a) / span * N).astype(np.int64), N - 1),
                    "a": a % N,
                    "b": b % N,
                    "a + b": (a + b) % N,
                    "a - b": (a - b) % N,
                }
                for v, k in vals.items():
                    tag = f"{'with' if inert else 'no'} inert, {'from 2' if two else 'from 5'}, {form}, {v}"
                    out[tag] = k.astype(np.int64)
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
    """Run the planted controls and, at the real stage, search every key on every head."""
    stage = os.environ["STAGE"]
    print(f"first split primes: {gaussian(False)[:6]}", flush=True)
    ks = streams()
    print(f"streams {len(ks)}; length {K}", flush=True)
    held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    for name, off in (("no inert, from 5, a > b, angle", 40), ("with inert, from 2, a odd, a + b", 40000)):
        k = ks[name]
        ct = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=k, off=off)
        sc, desc = e4.search(ct, k, held)
        print(f"control {name} at offset {off}: {sc:.3f} ({desc[:24]}); hit {sc >= d2.HIT}", flush=True)
    if stage != "real":
        return
    rules_clean("567")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, list(ks.items())) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"searches {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}, hits {(real >= d2.HIT).sum()}")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[0]:.3f} (null {r[1]:.3f}) seg {r[3]} {r[2]} {r[4]}", flush=True)


if __name__ == "__main__":
    main()
