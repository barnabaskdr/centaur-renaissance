"""Round #494: a key from the bytes of a compressed held text, near-random and fully determined by the file. raw
deflate covers gzip less its 10-byte header, an offset. Bytes read mod 29, rejecting 232 and up, or as one base-29
number.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.book_codes_and_word_keys.compressed_text_bytes
"""

import bz2
import functools
import lzma
import operator
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import SIZE, search
from liber_primus.keysearch.prime_digit_expansions.concatenated_decimal_primes import cipher_ioc
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

CHUNK, N = 8, lp.N


def deflate(data: bytes, *, level: int) -> bytes:
    """Return the raw deflate stream of the data at a compression level."""
    z = zlib.compressobj(level, zlib.DEFLATED, -15)
    return z.compress(data) + z.flush()


METHODS = {
    "deflate 6": lambda b: deflate(b, level=6),
    "deflate 9": lambda b: deflate(b, level=9),
    "bzip2": bz2.compress,
    "xz": lzma.compress,
}


def base29(raw: bytes) -> np.ndarray:
    """Return the base-29 digits of the bytes read as one big-endian integer."""
    v, out = int.from_bytes(raw[:SIZE], "big"), []
    while v and len(out) < SIZE:
        v, d = divmod(v, N)
        out.append(d)
    return np.array(out[::-1], dtype=np.int64)


def readings(raw: bytes) -> dict[str, np.ndarray]:
    """Return the bytes read mod 29, with bytes of 232 and up rejected, and as a base-29 number."""
    a = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    return {"mod": a % N, "reject": a[a < 232] % N, "base 29": base29(raw)}


def streams() -> dict[str, np.ndarray]:
    """Return the key streams from compressing each held text by each method."""
    held = {k: v.encode("utf-8") for k, v in k1.raw_texts().items()}
    held["solved Liber Primus, Latin"] = lp.latin(
        [r for w in functools.reduce(operator.iadd, lp.plain_segments(), []) for r in w]
    ).encode("ascii")
    out = {}
    for t, data in held.items():
        for m, f in METHODS.items():
            for r, k in readings(f(data)).items():
                # A short text's stream repeats, as a script cycling its key would.
                out[f"{t} {m} {r}"] = np.resize(k[:SIZE], SIZE)
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Print the cipher IoC range of the streams and search those inside the uniform-key band."""
    ks = streams()
    v = np.array([cipher_ioc(k) for k in ks.values()])
    print(
        f"streams {len(ks)}; cipher ioc {v.min():.4f} to {v.max():.4f}, above 1.0013 {(v > 1.0013).sum()}", flush=True
    )
    rng = np.random.default_rng(494)
    names = list(ks)
    best, reach = -99.0, 0
    for j in range(40):
        name = names[int(rng.integers(len(names)))]
        k = ks[name]
        s, off = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD)), int(rng.integers(0, 4000))
        plant = k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=k[off:], off=0)
        sc = search(c=plant, keys={name: k}, model=HELD)[f"{name}, sign +1"][0]
        best, reach = max(best, sc), reach + (sc >= -4.5)
        print(f"control {j} {name}: {sc:.3f}", flush=True)
    print(f"controls reach {reach} of 40, best {best:.3f}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    chunks = [dict(list(ks.items())[j : j + CHUNK]) for j in range(0, len(ks), CHUNK)]
    items = [(i, c, cn, part) for part in chunks for i, c, cn in d2.CIPHERS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, items) for r in part]
    k1.report(label=f"#494 compressed texts ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    sys.exit(main())
