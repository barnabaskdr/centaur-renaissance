"""Round #229: c = p + s_j k_j with a sign per key position j from parity, primality, the Legendre symbol mod 29 or the
page-56 hash's bits, over page 56's phi(prime) stream, the primes, the primers and #008.5's number keys; #008.2's
stream search under the skip rule, with one planted control per sign sequence.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.sign_rules.positional_sign_rules
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys import artefact_byte_keystreams as e4
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

LENGTH = e4.SPAN + 600
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
SIEVE = np.ones(1_000_000, dtype=bool)
SIEVE[:2] = False
for _q in range(2, 1000):
    if SIEVE[_q]:
        SIEVE[_q * _q :: _q] = False
PRIMES = np.flatnonzero(SIEVE)[:LENGTH]
QR = np.zeros(lp.N, dtype=bool)
QR[[x * x % lp.N for x in range(1, lp.N)]] = True


def legendre(x: np.ndarray) -> np.ndarray:
    """Return +1 where x mod 29 is zero or a quadratic residue, else -1."""
    return np.where((x % lp.N == 0) | QR[x % lp.N], 1, -1)


def signs(k: np.ndarray) -> dict[str, np.ndarray]:
    """Return the eight sign sequences for a key laid out to LENGTH positions."""
    j = np.arange(LENGTH)
    bits = np.unpackbits(np.frombuffer(k1.DWH, dtype=np.uint8))
    lsb = np.unpackbits(np.frombuffer(k1.DWH, dtype=np.uint8), bitorder="little")
    return {
        "alternating": np.where(j % 2 == 0, 1, -1),
        "j prime": np.where(SIEVE[j], -1, 1),
        "j + 1 prime": np.where(SIEVE[j + 1], -1, 1),
        "(j + 1 | 29)": legendre(x=j + 1),
        "(p_j | 29)": legendre(x=PRIMES),
        "hash bits, msb first": np.where(bits[j % 512] == 1, -1, 1),
        "hash bits, lsb first": np.where(lsb[j % 512] == 1, -1, 1),
        "(k_j | 29)": legendre(x=k),
    }


def bases() -> dict[str, np.ndarray]:
    """Return the base key streams: phi(prime), prime, the primers and the number keys."""
    out = {"phi(prime)": (PRIMES - 1) % lp.N, "prime": PRIMES % lp.N}
    rep = {w: runes(w) for w in k1.PRIMERS} | k1.number_lists()
    out |= {n: np.resize(np.asarray(k, dtype=np.int64), LENGTH) for n, k in rep.items()}
    return {n: k.astype(np.int64) for n, k in out.items()}


def _work(item: tuple[str, str, np.ndarray]) -> list[tuple]:
    form, name, k = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, desc = e4.search(c=c, k=k, model=d2.MODEL)
        null, _ = e4.search(c=cn, k=k, model=d2.MODEL)
        rows.append((real, null, f"{name} [{form}]", i, desc))
    return rows


def main() -> None:
    """Plant one control per sign sequence, then search every signed key under the skip rule."""
    bs = bases()
    jobs = [(f, n, (s * k) % lp.N) for n, k in bs.items() for f, s in signs(k=k).items()]
    print(f"python {sys.version.split()[0]}; bases {len(bs)}; signed keys {len(jobs)}; length {LENGTH}", flush=True)
    phi = bs["phi(prime)"]
    ctrl = {}
    for f, s in signs(k=phi).items():
        k = (s * phi) % lp.N
        ctrl[f] = e4.search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=1000), k=k, model=HELD)[0]
    print(f"controls: { {f: round(v, 3) for f, v in ctrl.items()} }", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_work, jobs, chunksize=2))
    for f in ctrl:
        fr = [r for job, rs in zip(jobs, rows, strict=True) if job[0] == f for r in rs]
        k1.report(label=f"#229 sign {f}, skip rule ({len(fr)} searches)", rows=fr, ctrl=ctrl[f])


if __name__ == "__main__":
    main()
