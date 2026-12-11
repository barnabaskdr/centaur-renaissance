"""Round #469: an RSW time-lock, base^(2^t) mod N on 3301's moduli, its state seeding the key, t up to 2^24. Each state
is read as a hash seed, as base-29 digits from either end or as an offset into φ(p_n) or p_n.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.time_lock_state
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.hash_and_cipher_keys.all_or_nothing_package import BYTES
from liber_primus.keysearch.number_theory_streams.multiplicative_orders import search
from liber_primus.keysearch.rsa_keystreams.rsa_modulus_keys import moduli
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

LIMIT, BASES = 1 << 24, (2, 3)
TIMES = sorted({1 << k for k in range(25)} | {3301, 1033, 761, 3301 * 1033, 3301 * 3301} | {10**k for k in range(1, 8)})
ENCODINGS, MODES, READS = ("bytes", "hex"), ("chain", "counter"), ("mod", "reject")


def squarings(item: tuple) -> dict[tuple, int]:
    """Square the base repeatedly and return the states at the requested times."""
    name, n, base = item
    x, out, want = base % n, {}, set(TIMES)
    for t in range(1, LIMIT + 1):
        x = x * x % n
        if t in want:
            out[(name, base, t)] = x
    return out


def streams(x: int) -> dict[str, np.ndarray]:
    """Return the hash-seeded and prime-offset key streams for a state."""
    raw = {"bytes": x.to_bytes((x.bit_length() + 7) // 8 or 1, "big"), "hex": f"{x:x}".encode()}
    out = {}
    for e, algo, mode, read in itertools.product(ENCODINGS, d2.HASHES, MODES, READS):
        b = d2.stream(raw[e], algo, mode, BYTES)
        out[f"{e} {algo} {mode} {read}"] = np.array([v % lp.N for v in b if read == "mod" or v < 232], dtype=np.int64)
    out["phi(p_n) offset"] = (P[x % OFFSETS : x % OFFSETS + NEED] - 1) % lp.N
    out["p_n offset"] = P[x % OFFSETS : x % OFFSETS + NEED] % lp.N
    return out


def digits(x: int) -> dict[str, np.ndarray]:
    """Return the state's base-29 digits from either end, padded for offsets."""
    d = []
    while x:
        x, r = divmod(x, lp.N)
        d.append(r)
    pad = [0] * (OFFSETS + NEED + 100 - len(d))
    return {"digits low": np.array(d + pad, dtype=np.int64), "digits high": np.array(d[::-1] + pad, dtype=np.int64)}


def read(c: list[int], x: int, model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Decrypt a head under every stream of a state at both signs and return the scores."""
    out = {}
    for name, k in streams(x).items():
        for sign in (1, -1):
            sc, p = decrypt(c, k=k, off=0, sign=sign, model=model)
            out[f"{name}, sign {sign:+d}"] = (float(sc), lp.latin(list(p)[:30]))
    return out | search(c, digits(x), model)


def _work(item: tuple) -> list[tuple]:
    label, x = item
    rows = []
    for i, c, cn in d2.CIPHERS:
        real, null = read(c, x, d2.MODEL), read(cn, x, d2.MODEL)
        rows += [(real[k][0], null[k][0], f"{label} {k}", i, real[k][1]) for k in real]
    return rows


def _control(item: tuple) -> float:
    c, x = item
    return max(v[0] for v in read(c, x, HELD).values())


def plant(rng: np.random.Generator, i: int) -> tuple[list[int], int]:
    """Return a head enciphered under a random state's key, and that state."""
    x = int.from_bytes(rng.bytes(512), "big") | 1
    ks = digits(x) if i % 3 == 0 else streams(x)
    name = list(ks)[int(rng.integers(len(ks)))]
    s = int(rng.integers(0, len(PLAIN[3]) - d2.HEAD))
    return k1.encipher(plain=PLAIN[3][s : s + d2.HEAD], k=ks[name], off=0), x


def main() -> None:
    """Run 30 planted controls, then (unless CONTROLS_ONLY) search every time-lock state."""
    rng = np.random.default_rng(469)
    print(f"times {len(TIMES)}, forms {len(streams(3)) + 2}", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(_control, [plant(rng, i) for i in range(30)]))
        print(f"controls: {sorted(round(r, 3) for r in runs)}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        jobs = [(m, n, b) for m, n in moduli().items() for b in BASES]
        states: dict[tuple, int] = {}
        for part in pool.map(squarings, jobs):
            states |= part
        print(f"states {len(states)}", flush=True)
        rows = [r for part in pool.map(_work, [(str(k), v) for k, v in states.items()]) for r in part]
    k1.report(label=f"#469 RSW time-lock ({len(rows)} searches)", rows=rows, ctrl=max(runs))


if __name__ == "__main__":
    sys.exit(main())
