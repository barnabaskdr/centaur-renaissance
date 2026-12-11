"""Round #428: runes numbered by a hash table's iteration order, Perl 5.8-5.16 and Python 2 reimplemented, keys of
Latin names, rune bytes, primes and indices; φ(p), p and the primers through #304's skip search under a relabelled
model.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.hash_table_order
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN, search
from liber_primus.keysearch.totient_stream_variants.prime_multipliers import P

PV = [int(p) for p in lp.primes(lp.N)]
KEYSETS = {
    "latin": [s.encode() for s in lp.LATIN],
    "rune bytes": [r.encode() for r in lp.RUNES],
    "prime strings": [str(p).encode() for p in PV],
    "index strings": [str(i).encode() for i in range(lp.N)],
}


def jenkins(key: bytes) -> int:
    """Perl's PERL_HASH before 5.18, with seed 0: Jenkins one-at-a-time."""
    h, m = 0, 0xFFFFFFFF
    for b in key:
        h = (h + b) & m
        h = (h + (h << 10)) & m
        h ^= h >> 6
    h = (h + (h << 3)) & m
    h ^= h >> 11
    return (h + (h << 15)) & m


def perl_order(keys: list[bytes], *, presize: int) -> list[int]:
    """Buckets prepend; hsplit doubles once the key count passes max and prepends moved entries; keys walks up."""
    size = presize or 8
    table: list[list[int]] = [[] for _ in range(size)]
    hashes = [jenkins(k) for k in keys]
    for n, h in enumerate(hashes):
        table[h & (size - 1)].insert(0, n)
        if n + 1 > size - 1 and not presize:
            new: list[list[int]] = [[] for _ in range(size)]
            for i in range(size):
                stay = []
                for e in table[i]:
                    if hashes[e] & size:
                        new[i].insert(0, e)
                    else:
                        stay.append(e)
                table[i] = stay
            table += new
            size *= 2
    return [e for chain in table for e in chain]


def py2_hash(key: bytes | str, *, bits: int) -> int:
    """Return the Python 2 string hash of a key at 32 or 64 bits."""
    codes = [ord(c) for c in key] if isinstance(key, str) else list(key)
    m = (1 << bits) - 1
    x = (codes[0] << 7) & m
    for c in codes:
        x = ((1000003 * x) & m) ^ c
    return x ^ len(codes)


def py2_order(hashes: list[int], *, bits: int) -> list[int]:
    """CPython 2 dict: open addressing, perturbed probes, a resize to four times used at two-thirds full."""
    m = (1 << bits) - 1

    def place(table: list, h: int, e: int) -> None:
        mask, i, per = len(table) - 1, h & (len(table) - 1), h
        while table[i & mask] is not None:
            i = ((i << 2) + i + per + 1) & m
            per >>= 5
        table[i & mask] = e

    table: list = [None] * 8
    for n, h in enumerate(hashes):
        place(table, h, n)
        if (n + 1) * 3 >= len(table) * 2:
            size = 8
            while size <= (n + 1) * 4:
                size <<= 1
            old, table = table, [None] * size
            for e in old:
                if e is not None:
                    place(table, hashes[e], e)
    return [e for e in table if e is not None]


def orders() -> dict[str, list[int]]:
    """Return the rune orders from Perl and Python 2 iteration orders for every key set."""
    out: dict[str, list[int]] = {}
    for name, ks in KEYSETS.items():
        for presize in (0, 32, 64):
            out[f"perl {name} presize {presize}"] = perl_order(ks, presize=presize)
        for bits in (32, 64):
            out[f"python {bits} {name}"] = py2_order([py2_hash(k, bits=bits) for k in ks], bits=bits)
    for bits in (32, 64):
        out[f"python {bits} unicode runes"] = py2_order([py2_hash(r, bits=bits) for r in lp.RUNES], bits=bits)
    out["python int primes"] = py2_order(PV, bits=64)
    unique: dict[tuple, str] = {}
    for name, order in out.items():
        if order != sorted(order):
            unique.setdefault(tuple(order), name)
    return {name: list(order) for order, name in unique.items()}


def setup(order: list[int]) -> tuple[np.ndarray, dict, list[list[int]]]:
    """Return the relabelling, relabelled key streams and relabelled plaintexts for an order."""
    sigma = np.argsort(order)
    keys = {"phi(p)": (P - 1) % lp.N, "p": P % lp.N}
    keys |= {w: np.resize(sigma[runes(w)], 5600).astype(np.int64) for w in k1.PRIMERS}
    return sigma, keys, [sigma[s].tolist() for s in PLAIN]


def _work(item: tuple) -> list[tuple]:
    name, order = item
    sigma, keys, plain = setup(order)
    model, out = lp.NGram(plain), []
    for i, c, cn in d2.CIPHERS:
        real = search(c=sigma[c].tolist(), keys=keys, model=model)
        null = search(c=sigma[cn].tolist(), keys=keys, model=model)
        out += [(real[k][0], null[k][0], f"{name} {k}", i, real[k][1]) for k in real]
    return out


def main() -> None:
    """Check the hash reimplementations, then search every rune order on the heads and copies."""
    if not (py2_hash(b"a", bits=64) == 12416037344 and jenkins(b"a") == 0xCA2E9442):
        raise ValueError("failed check: py2_hash(b'a', bits=64) == 12416037344 and jenkins(b'a') == 3392050242")
    os_ = orders()
    print(f"python {sys.version.split()[0]}; orders {len(os_)}", flush=True)
    rng = np.random.default_rng(428)
    best = -99.0
    names = list(os_)
    for name in (names[0], names[len(names) // 2], names[-1]):
        print(f"{name}: {os_[name]}", flush=True)
        _sigma, keys, plain = setup(os_[name])
        held = lp.NGram([s for n, s in enumerate(plain) if n != 3])
        runs = []
        for _ in range(10):
            s, off = int(rng.integers(0, len(plain[3]) - d2.HEAD)), int(rng.integers(0, 4000))
            plant = k1.encipher(plain=plain[3][s : s + d2.HEAD], k=keys["phi(p)"][off:], off=0)
            runs.append(search(c=plant, keys={"phi(p)": keys["phi(p)"]}, model=held)["phi(p), sign +1"][0])
        best = max(best, *runs)
        print(f"controls {sorted(round(r, 3) for r in runs)}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for part in pool.map(_work, list(os_.items())) for r in part]
    k1.report(label=f"#428 hash-iteration orders ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
