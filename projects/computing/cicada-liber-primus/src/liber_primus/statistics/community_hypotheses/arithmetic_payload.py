"""Round #308: each unsolved segment arithmetic-encoded under "repeat the previous rune with probability r, else
uniform over the other 28" with exact integers, its leading bytes checked for file and OpenPGP headers, beside
shuffles.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.arithmetic_payload
"""

import gzip
import sys
from fractions import Fraction

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.skip_key_decoder import dshuffle

RATES = {
    "observed 86/12947": Fraction(86, 12947),
    "1/150": Fraction(1, 150),
    "1/128": Fraction(1, 128),
    "1/100": Fraction(1, 100),
}
NB, REPS = 64, 20
MAGIC = (b"\x1f\x8b\x08", b"PK\x03\x04", b"\x89PNG", b"\xff\xd8\xff", b"7z\xbc\xaf", b"\xfd7zX")


def weights(prev: int | None, *, r: Fraction) -> list[int]:
    """Return the integer symbol weights for the next rune given the previous one and repeat rate r."""
    if prev is None:
        return [1] * lp.N
    a, b = r.numerator, r.denominator
    return [28 * a if s == prev else b - a for s in range(lp.N)]


def encode(runes: list[int], *, r: Fraction) -> bytes:
    """Arithmetic-encode a rune sequence under the repeat model and return its leading NB bytes."""
    lo, w, d, prev = 0, 1, 1, None
    for x in runes:
        ws = weights(prev=prev, r=r)
        t = sum(ws)
        lo, w, d = lo * t + w * sum(ws[:x]), w * ws[x], d * t
        prev = x
    return ((lo << (8 * NB)) // d).to_bytes(NB, "big")


def decode(payload: bytes, *, r: Fraction) -> list[int]:
    """Invert encode: recover the rune sequence that the payload bytes arithmetic-decode to."""
    m = 8 * len(payload)
    v = 2 * int.from_bytes(payload, "big") + 1
    lo, w, d, prev, out = 0, 1, 1, None, []
    while w << (m + 1) > d:
        ws = weights(prev=prev, r=r)
        t, cum = sum(ws), 0
        for s in range(lp.N):
            if v * d * t < (lo * t + w * (cum + ws[s])) << (m + 1):
                break
            cum += ws[s]
        lo, w, d = lo * t + w * cum, w * ws[s], d * t
        out.append(s)
        prev = s
    return out


def pgp(b: bytes) -> bool:
    """Return True if the bytes open with a plausible OpenPGP packet header."""
    if not b[0] & 0x80:
        return False
    tag = b[0] & 0x3F if b[0] & 0x40 else (b[0] >> 2) & 0x0F
    body = b[1:] if b[0] & 0x40 else b[1 + (1, 2, 4, 0)[b[0] & 3] :]
    return (
        (tag == 8 and body[0] <= 3)
        or (tag == 3 and body[0] == 4 and 1 <= body[1] <= 13)
        or (tag == 1 and body[0] == 3)
        or (tag == 11 and body[0] in b"btu")
    )


def matches(b: bytes) -> bool:
    """Return True if the bytes carry a bzip2, known magic or OpenPGP header."""
    bz = b[:3] == b"BZh" and 0x31 <= b[3] <= 0x39
    return bz or any(b.startswith(m) for m in MAGIC) or pgp(b=b)


def flip(b: bytes) -> bytes:
    """Return the bytes with the bit order of each byte reversed."""
    return bytes(int(f"{x:08b}"[::-1], 2) for x in b)


def scan(segs: list[list[int]]) -> list[str]:
    """Encode each unsolved segment at every rate, in both bit orders, and list the header hits."""
    hits = []
    for i, s in zip(lp.UNSOLVED, segs, strict=True):
        for name, r in RATES.items():
            b = encode(runes=s, r=r)
            for order, bb in (("as decoded", b), ("bits reversed", flip(b=b))):
                if matches(b=bb):
                    hits.append(f"segment {i}, r {name}, {order}: {bb[:16].hex()}")
    return hits


def main() -> None:
    """Plant a gzip payload as a control, then scan the unsolved segments and shuffles for headers."""
    rng = np.random.default_rng(308)
    text = lp.latin([r for ws in lp.plain_segments() for w in ws for r in w][:2000]).encode()
    payload = gzip.compress(text, mtime=0)[:100]
    plant = {name: encode(runes=decode(payload=payload, r=r), r=r)[:3] == payload[:3] for name, r in RATES.items()}
    segs = [[r for w in lp.segments()[i][0] for r in w] for i in lp.UNSOLVED]
    print(f"python {sys.version.split()[0]}; plant recovered {plant}; gate {all(plant.values())}", flush=True)
    real = scan(segs=segs)
    null = [h for _ in range(REPS) for h in scan(segs=[list(dshuffle(np.array(s), rng=rng)) for s in segs])]
    rate = len(null) / (REPS * 72)
    print(f"#308 null matches {len(null)} of {REPS * 72} candidates (rate {rate:.4f}); real matches {len(real)} of 72")
    for h in real:
        print(f"   real {h}")
    for h in null[:5]:
        print(f"   null {h}")
    print(f"#308 hit {bool(real) and rate < 1 / 72 and all(plant.values())}")


if __name__ == "__main__":
    main()
