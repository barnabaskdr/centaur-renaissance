"""Round #592: phrase-keyed stream ciphers (Salsa20 and ChaCha20 under pycryptodomex, key SHA-256 or SHA-512 of the
seed, nonce 0 or a book number) and PBKDF2-HMAC (hashlib; book salts and iteration counts) on #324's seeds, bytes
mod 29 or rejected at 232 and above, through the skip beam on every key.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.phrase_keyed_stream_ciphers
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators.phrase_seeded_generators import search
from liber_primus.keysearch.prng_era_generators.python_seed_streams import INTS, LENGTH
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

NBYTES, CHUNK = 640, 2000
NONCES = (0, 3301, 1033, 761)
SALTS = (b"3301", b"1033", b"cicada", b"")
ITERS = (1033, 3301, 1000, 4096)
PRFS = ("sha1", "sha256", "sha512")
CIPHERS = {"Salsa20": 8, "ChaCha20 (8-byte nonce)": 8, "ChaCha20 (RFC 7539 nonce)": 12}
PY = sys.executable
GEN = """import json, sys
from Cryptodome.Cipher import ChaCha20, Salsa20
for line in sys.stdin:
    c, k, n = json.loads(line)
    mod = Salsa20 if c == "Salsa20" else ChaCha20
    print(mod.new(key=bytes.fromhex(k), nonce=bytes.fromhex(n)).encrypt(bytes(%d)).hex())
"""


def seed_bytes(seed: bytes | int) -> bytes:
    """Return a seed as bytes, encoding integers as decimal text."""
    return seed if isinstance(seed, bytes) else str(seed).encode()


def readings(raw: bytes, *, label: str) -> list[tuple[str, list[int]]]:
    """Return the mod-29 and rejection readings of raw bytes as key streams."""
    rej = [b % lp.N for b in raw if b < 232]
    out = [(f"{label} mod", [b % lp.N for b in raw[:LENGTH]])]
    return out + ([(f"{label} reject", rej[:LENGTH])] if len(rej) >= LENGTH else [])


def stream_keys(seeds: list[bytes | int]) -> list[tuple[str, list[int]]]:
    """Return the Salsa20 and ChaCha20 key streams for every seed, hash and nonce."""
    jobs = []
    for seed in seeds:
        for h in ("sha256", "sha512"):
            key = hashlib.new(h, seed_bytes(seed)).digest()[:32]
            for c, nl in CIPHERS.items():
                for n in NONCES:
                    jobs.append((f"{str(seed)[:40]} {c} {h} nonce {n}", c, key.hex(), n.to_bytes(nl, "little").hex()))
    res = subprocess.run(
        [PY, "-I", "-c", GEN.replace("%d", str(NBYTES))],
        input="\n".join(json.dumps([c, k, n]) for _, c, k, n in jobs),
        capture_output=True,
        text=True,
        check=True,
    )
    raws = [bytes.fromhex(ln) for ln in res.stdout.split()]
    if len(raws) != len(jobs):
        raise ValueError(f"keystreams {len(raws)} for {len(jobs)} jobs")
    return [r for (lb, *_), raw in zip(jobs, raws, strict=True) for r in readings(raw=raw, label=lb)]


def _kdf(seed: bytes | int) -> list[tuple[str, list[int]]]:
    out = []
    for prf in PRFS:
        for salt in SALTS:
            for it in ITERS:
                raw = hashlib.pbkdf2_hmac(prf, seed_bytes(seed), salt, it, dklen=NBYTES)
                out += readings(raw=raw, label=f"{str(seed)[:40]} PBKDF2-{prf} salt {salt!r} {it}")
    return out


def checks() -> bool:
    """Return whether the runtime gives RFC 7539's section 2.4.2 ciphertext's first bytes for its key and nonce."""
    key, nonce = bytes(range(32)).hex(), bytes.fromhex("000000000000004a00000000").hex()
    code = f"from Cryptodome.Cipher import ChaCha20; c = ChaCha20.new(key=bytes.fromhex('{key}'), nonce="
    code += f"bytes.fromhex('{nonce}')); c.seek(64); print(c.encrypt(b'Ladies and Gentlemen of the class of').hex())"
    res = subprocess.run([PY, "-I", "-c", code], capture_output=True, text=True, check=True)
    return res.stdout.strip().startswith("6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0b")


def _beam(item: tuple[int, list[int], list[int], list[str], np.ndarray]) -> tuple[int, tuple, tuple]:
    i, c, cn, names, ks = item
    return i, search(c=c, names=names, ks=ks, model=d2.MODEL), search(c=cn, names=names, ks=ks, model=d2.MODEL)


def _plant(item: tuple[list[str], np.ndarray, int]) -> float:
    names, ks, j = item
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=ks[j], off=0)
    return search(c=plant, names=names, ks=ks[j : j + 1], model=HELD)[0]


def main() -> None:
    """Check the ciphers, then search every stream and PBKDF2 key on the heads and copies."""
    t = time.time()
    seeds = [*d2.seeds(), *INTS]
    ok = checks()
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = stream_keys(seeds=seeds) + [r for rs in pool.map(_kdf, seeds) for r in rs]
    names, ks = [n for n, _ in rows], np.array([k for _, k in rows], dtype=np.int64)
    print(f"python {sys.version.split()[0]}; seeds {len(seeds)}; keys {len(names)}; RFC 7539 check {ok}", flush=True)
    if not ok:
        return
    rng = np.random.default_rng(592)
    stream_n = sum(" nonce " in n for n in names)
    picks = [int(j) for j in rng.choice(stream_n, 5, replace=False)]
    picks += [int(j) for j in stream_n + rng.choice(len(names) - stream_n, 5, replace=False)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        ctrls = list(pool.map(_plant, [(names, ks, j) for j in picks]))
        print(f"controls {[round(c, 3) for c in ctrls]}; found {sum(c >= d2.HIT for c in ctrls)} of 10", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        jobs = [
            (i, list(c), list(cn), names[a : a + CHUNK], ks[a : a + CHUNK])
            for i, c, cn in d2.CIPHERS
            for a in range(0, len(names), CHUNK)
        ]
        parts = list(pool.map(_beam, jobs))
    out = []
    for i, _, _ in d2.CIPHERS:
        mine = [(r, n) for h, r, n in parts if h == i]
        real = max((r for r, _ in mine), key=lambda x: x[0])
        out.append((real[0], max(n[0] for _, n in mine), "stream ciphers and PBKDF2", i, real[1]))
    k1.report(label=f"#592 phrase-keyed stream ciphers and PBKDF2 ({len(names)} keys)", rows=out, ctrl=max(ctrls))
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
