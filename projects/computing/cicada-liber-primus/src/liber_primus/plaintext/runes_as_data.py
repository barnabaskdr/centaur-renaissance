"""Round #182: the unsolved runes read directly as data. Each segment and the whole stream become bytes as one base-29
number (either order) or, through the mod-28 step stream, one base-28 number; first bytes are checked against file
signatures, and entropy, lzma ratio, printable share and chi-square against 1,000 copies.
Usage: lab.py run cicada-liber-primus liber_primus.plaintext.runes_as_data
"""

import gzip
import lzma
import sys
import time

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

COPIES, Z, GATE = 1_000, 4.0, 7
DIGITS = "0123456789abcdefghijklmnopqrs"
MAGIC = {
    "gzip": b"\x1f\x8b\x08",
    "bzip2": b"BZh",
    "xz": b"\xfd7zXZ\x00",
    "zip": b"PK\x03\x04",
    "7z": b"7z\xbc\xaf\x27\x1c",
    "PNG": b"\x89PNG",
    "JPEG": b"\xff\xd8\xff",
    "GIF": b"GIF8",
    "PDF": b"%PDF",
    "ELF": b"\x7fELF",
    "PGP armour": b"-----BEGIN PGP",
}
READINGS = ("base 29, first rune high", "base 29, first rune low", "base 28 steps, chain +", "base 28 steps, chain -")


def steps(c: np.ndarray, sign: int) -> np.ndarray:
    """Return the mod-28 steps between successive distinct runes."""
    d = np.diff(c) % lp.N
    return ((sign * d[d != 0]) % lp.N - 1) % 28


def to_bytes(digits: np.ndarray, *, base: int) -> bytes:
    """Return the digits read as one number in the base, as big-endian bytes."""
    n = int("".join(DIGITS[x] for x in digits), base)
    return n.to_bytes((n.bit_length() + 7) // 8, "big")


def read(c: np.ndarray, reading: int) -> bytes:
    """Return the bytes one reading gives for a rune stream."""
    if reading == 0:
        return to_bytes(digits=c, base=29)
    if reading == 1:
        return to_bytes(digits=c[::-1], base=29)
    return to_bytes(digits=steps(c=c, sign=1 if reading == 2 else -1), base=28)


def stats(b: bytes) -> np.ndarray:
    """Return the entropy, lzma ratio, printable share and chi-square of the bytes."""
    a = np.frombuffer(b, dtype=np.uint8)
    n = np.bincount(a, minlength=256).astype(np.float64)
    p = n[n > 0] / len(a)
    exp = len(a) / 256
    return np.array(
        [
            float(-(p * np.log2(p)).sum()),
            len(lzma.compress(b)) / len(b),
            float(((a >= 32) & (a < 127)).mean()),
            float(((n - exp) ** 2 / exp).sum()),
        ]
    )


def null(c: np.ndarray, reading: int, rng: np.random.Generator) -> np.ndarray:
    """Return the statistics of doublet-keeping copies read the same way."""
    out = []
    for _ in range(COPIES):
        if reading < 2:
            x = np.array(dshuffle(c=c, rng=rng), dtype=np.int64)
        else:
            sign = 1 if reading == 2 else -1
            e = rng.permutation(steps(c=c, sign=sign))
            x = np.concatenate([[c[0]], (c[0] + sign * np.cumsum(e + 1)) % lp.N])
        out.append(stats(b=read(c=x, reading=reading)))
    return np.array(out)


def signature(b: bytes) -> list[str]:
    """Return the names of the file signatures the bytes start with."""
    return [name for name, m in MAGIC.items() if b.startswith(m)]


def digits_of(n: int, *, base: int, length: int) -> np.ndarray:
    """Return n's digits in the base, padded to the length."""
    out = []
    for _ in range(length):
        n, r = divmod(n, base)
        out.append(r)
    return np.array(out[::-1], dtype=np.int64)


def plant(data: bytes, length: int, reading: int, rng: np.random.Generator) -> np.ndarray:
    """Return runes of the given length that a reading turns back into a prefix of data."""
    base = 29 if reading < 2 else 28
    count = length if reading < 2 else length - 1
    nbytes = int(count * np.log2(base) // 8) - 1
    dg = digits_of(n=int.from_bytes(data[:nbytes], "big"), base=base, length=count)
    if reading == 0:
        return dg
    if reading == 1:
        return dg[::-1]
    sign, c0 = (1 if reading == 2 else -1), int(rng.integers(lp.N))
    return np.concatenate([[c0], (c0 + sign * np.cumsum(dg + 1)) % lp.N])


def main() -> None:
    # the whole stream is one 12,947-digit number, past Python's default string-conversion cap
    """Read every unit four ways and compare each statistic with its copies."""
    sys.set_int_max_str_digits(0)
    rng = np.random.default_rng(182)
    t = time.time()
    segs = lp.segments()
    units = {f"segment {i}": np.array([r for w in segs[i][0] for r in w], dtype=np.int64) for i in lp.UNSOLVED}
    units = {k: v for k, v in units.items() if len(v) >= 200}
    units["whole stream"] = np.concatenate(list(units.values()))
    print(f"python {sys.version.split()[0]}; units {[(k, len(v)) for k, v in units.items()]}; copies {COPIES}")
    print("statistics: entropy bits/byte, lzma ratio, printable share, byte chi-square", flush=True)
    hits = []
    for name, c in units.items():
        for r, label in enumerate(READINGS):
            b = read(c=c, reading=r)
            real, nl = stats(b=b), null(c=c, reading=r, rng=rng)
            z = (real - nl.mean(axis=0)) / nl.std(axis=0)
            sig = signature(b=b)
            flag = sig or bool((np.abs(z) >= Z).any())
            print(
                f"   {name}, {label}: {len(b)} bytes, first {b[:4].hex()}; "
                f"real {np.round(real, 4).tolist()}; z {np.round(z, 2).tolist()}; signatures {sig}{' HIT' if flag else ''}"
            )
            if flag:
                hits.append(f"{name}, {label}")
        print(f"   {time.time() - t:.0f} s", flush=True)
    english = " ".join(lp.latin(w) for ws in lp.plain_segments() for w in ws).encode("ascii")
    found = 0
    for r, label in enumerate(READINGS):
        for kind, data in (("gzip", gzip.compress(english)), ("ASCII", english)):
            length = len(units[str(rng.choice([k for k in units if k != "whole stream"]))])
            c = plant(data=data, length=length, reading=r, rng=rng)
            b = read(c=c, reading=r)
            nl = null(c=c, reading=r, rng=rng)
            z = (stats(b=b) - nl.mean(axis=0)) / nl.std(axis=0)
            ok = bool(signature(b=b)) if kind == "gzip" else bool((np.abs(z) >= Z).any())
            found += ok
            print(
                f"   control {label}, {kind}, {length} runes: first {b[:4].hex()}; z {np.round(z, 2).tolist()}; found {ok}"
            )
    gate = found >= GATE
    print(f"power gate: {found} of 8, {'passed' if gate else 'void'}")
    print(f"hits: {(hits if gate else 'gate failed') or 'none'}; finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
