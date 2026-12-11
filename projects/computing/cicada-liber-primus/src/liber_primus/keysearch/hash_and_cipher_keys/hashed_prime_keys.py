"""Round #434: one key rune per prime, k_n = H(p_n or φ(p_n)) mod 29, six hashes over decimal, hex or raw bytes, first
byte or whole digest reduced, one continuous stream through #304's skip search on the eight heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.hashed_prime_keys
"""

import hashlib
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, search
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

SIZE = OFFSETS + NEED
FORMS = list(itertools.product(d2.HASHES, ("decimal", "hex", "raw"), ("p", "phi"), ("first byte", "digest")))


def encode(x: int, *, form: str) -> bytes:
    """Return an integer as decimal, hex or raw big-endian bytes."""
    if form == "decimal":
        return str(x).encode()
    return f"{x:x}".encode() if form == "hex" else x.to_bytes((x.bit_length() + 7) // 8, "big")


def stream(algo: str, form: str, source: str, read: str) -> np.ndarray:
    """Return the key rune per prime hashed with an algorithm, form, source and reading."""
    out = []
    for p in P[:SIZE].tolist():
        d = hashlib.new(algo, encode(p - (source == "phi"), form=form)).digest()
        out.append(d[0] % lp.N if read == "first byte" else int.from_bytes(d, "big") % lp.N)
    return np.array(out, dtype=np.int64)


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Run the planted controls, then every hashed prime stream on the heads and permuted copies."""
    ks = {" ".join(f): stream(*f) for f in FORMS}
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    rng = np.random.default_rng(434)
    names = list(ks)
    best = -99.0
    for name in (names[0], names[17], names[40], names[-1]):
        k, runs = ks[name], []
        print(f"{name}: ioc {lp.ioc(k):.3f}", flush=True)
        for _ in range(10):
            s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
            runs.append(search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0])
        best = max(best, *runs)
        print(f"controls {name}: {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, [(i, c, cn, ks) for i, c, cn in d2.CIPHERS]) for r in part]
    k1.report(label=f"#434 per-prime hash ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
