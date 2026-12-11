"""Roadmap #006.3: 2014-era stream ciphers keyed by in-book phrases. RC4 keystreams, and `openssl enc` over zero bytes
with OpenSSL 1.0.1's defaults (EVP_BytesToKey with MD5, no salt) for AES-128/256 in CBC and CTR, triple DES and
Blowfish. Key bytes map mod 29 or by rejecting bytes >= 232, decrypted as in #004.2 under the shared rule.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.hash_and_cipher_keys.era_stream_ciphers
"""

import hashlib
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.hash_derived_keys import (
    CIPHERS,
    HEAD,
    HIT,
    MODEL,
    OFFSETS,
    best_over,
    plain,
    seeds,
)

NBYTES = 4 * (HEAD + OFFSETS) + 64
OPENSSL = "/opt/homebrew/bin/openssl"
ENC = {"aes-128-cbc": (16, 16), "aes-256-cbc": (32, 16), "aes-128-ctr": (16, 16), "aes-256-ctr": (32, 16)}
ENC |= {"des-ede3-cbc": (24, 8), "bf-cbc": (16, 8)}


def rc4(key: bytes, n: int) -> bytes:
    """Return n bytes of RC4 keystream for a key."""
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) % 256
        s[i], s[j] = s[j], s[i]
    out, i, j = bytearray(), 0, 0
    for _ in range(n):
        i = (i + 1) % 256
        j = (j + s[i]) % 256
        s[i], s[j] = s[j], s[i]
        out.append(s[(s[i] + s[j]) % 256])
    return bytes(out)


def bytes_to_key(password: bytes, *, klen: int, ivlen: int) -> tuple[bytes, bytes]:
    """EVP_BytesToKey with MD5, one iteration and no salt, as `openssl enc -nosalt` did by default before 1.1.0."""
    d, prev = b"", b""
    while len(d) < klen + ivlen:
        prev = hashlib.md5(prev + password).digest()
        d += prev
    return d[:klen], d[klen : klen + ivlen]


def openssl_zero(cipher: str, *, password: bytes) -> bytes:
    """Return the openssl enc output over zero bytes for a cipher and password."""
    k, iv = bytes_to_key(password=password, klen=ENC[cipher][0], ivlen=ENC[cipher][1])
    cmd = [OPENSSL, "enc", f"-{cipher}", "-K", k.hex(), "-iv", iv.hex(), "-nopad"]
    if cipher == "bf-cbc":
        cmd += ["-provider", "legacy", "-provider", "default"]
    r = subprocess.run(cmd, input=bytes(NBYTES), capture_output=True, check=True)
    return r.stdout


def keys(seed: bytes):
    """Yield the mod-29 and rejection key streams of RC4 and each openssl cipher for a seed."""
    raws = {"rc4": rc4(key=seed, n=NBYTES)} | {c: openssl_zero(cipher=c, password=seed) for c in ENC}
    for name, raw in raws.items():
        yield f"{name} mod", [b % lp.N for b in raw]
        yield f"{name} reject", [b % lp.N for b in raw if b < 232]


def work(seed: bytes) -> list[tuple]:
    """Return the scores of every key stream of a seed on every head and its permuted copy."""
    out = []
    for name, k in keys(seed=seed):
        for i, c, cn in CIPHERS:
            sc, desc = best_over(c, k=k, model=MODEL)
            scn, _ = best_over(cn, k=k, model=MODEL)
            out.append((sc, scn, seed[:40], name, i, desc))
    return out


def checks() -> None:
    """Check RC4 against its test vector and the key derivation against openssl."""
    vec = rc4(key=b"Key", n=9)
    print(f"RC4 test vector Key/Plaintext → {bytes(a ^ b for a, b in zip(vec, b'Plaintext', strict=True)).hex()}")
    print("   expected bbf316e8d940af0ad3")
    k, iv = bytes_to_key(password=b"3301", klen=32, ivlen=16)
    ref = subprocess.run(
        [OPENSSL, "enc", "-aes-256-cbc", "-md", "md5", "-nosalt", "-k", "3301", "-P"], capture_output=True, check=True
    ).stdout.decode()
    print(
        f"bytes_to_key matches `openssl enc -md md5 -nosalt -P`: {k.hex().upper() in ref and iv.hex().upper() in ref}"
    )


def main() -> None:
    """Run the reference checks, then every seed and cipher on the heads and permuted copies."""
    checks()
    sd = seeds()
    print(
        f"python {sys.version.split()[0]}; seeds {len(sd)}; ciphers rc4 + {len(ENC)} openssl x mod/reject; "
        f"segments {len(CIPHERS)}; offsets {OFFSETS}; signs 2; hit at >= {HIT}"
    )
    ctrl_model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    k = dict(keys(seed=b"A WARNING"))["aes-128-cbc reject"]
    out, j = [], 5
    for pr in plain[3][:HEAD]:
        c = (pr + k[j]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + k[j]) % lp.N
            j += 1
        out.append(c)
    sc, desc = best_over(out, k=k, model=ctrl_model)
    print(f"control: segment 4 under aes-128-cbc of 'A WARNING' at offset 5 → {sc:.3f} ({desc[:22]}); hit: {sc >= HIT}")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, sd, chunksize=4) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"decryptions {len(rows)}: real max {real.max():.3f}, null max {null.max():.3f}; real hits "
        f"{int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; trials clause: {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) seed {r[2]!r} {r[3]} segment {r[4]} {r[5]}")


if __name__ == "__main__":
    main()
