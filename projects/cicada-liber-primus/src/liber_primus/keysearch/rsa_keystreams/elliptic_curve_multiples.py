"""Round #429: elliptic-curve multiples as the key: x or y of nG on secp256k1, mod 29 or as base-29 digits, and on
small curves over 3301 and 1033, each G the first point by x, through #304's skip search on the eight heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.rsa_keystreams.elliptic_curve_multiples
"""

import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.rsa_keystreams.signature_integers import digits
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, NEED, OFFSETS, PLAIN, search

SIZE = OFFSETS + NEED
FIELD = 2**256 - 2**32 - 977
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8


def add(a: tuple | None, b: tuple, curve_a: int, p: int) -> tuple | None:
    """Return the sum of two curve points in affine form, None for the point at infinity."""
    if a is None:
        return b
    if a[0] == b[0]:
        if (a[1] + b[1]) % p == 0:
            return None
        s = (3 * a[0] * a[0] + curve_a) * pow(2 * a[1], -1, p) % p
    else:
        s = (b[1] - a[1]) * pow(b[0] - a[0], -1, p) % p
    x = (s * s - a[0] - b[0]) % p
    return x, (s * (a[0] - x) - a[1]) % p


def multiples(g: tuple, *, curve_a: int, p: int, count: int) -> list[tuple]:
    """nG for n from 1, stopping at the point at infinity."""
    out, q = [], None
    for _ in range(count):
        q = add(q, g, curve_a, p)
        if q is None:
            break
        out.append(q)
    return out


def first_point(a: int, *, b: int, p: int) -> tuple | None:
    """Return the first point of y^2 = x^3 + ax + b mod p by x, or None."""
    roots: dict[int, int] = {}
    for y in range(p - 1, 0, -1):
        roots[y * y % p] = y
    for x in range(1, p):
        if (y := roots.get((x**3 + a * x + b) % p)) is not None:
            return x, y
    return None


def streams() -> dict[str, np.ndarray]:
    """Return the x and y multiple streams for secp256k1 and the small curves."""
    out = {}
    pts = multiples((GX, GY), curve_a=0, p=FIELD, count=SIZE)
    for axis, read in itertools.product((0, 1), ("mod 29", "base 29")):
        name = f"secp256k1 {'xy'[axis]} {read}"
        if read == "mod 29":
            out[name] = np.array([q[axis] % lp.N for q in pts], dtype=np.int64)
        else:
            d = [x for q in pts[: SIZE // 40] for x in digits(n=q[axis])]
            out[name] = np.array(d[:SIZE], dtype=np.int64)
    for p, a, b in itertools.product((3301, 1033), (0, 1, -3), (1, 7, 1033, 3301)):
        if (4 * a**3 + 27 * b**2) % p == 0 or not (g := first_point(a, b=b, p=p)):
            continue
        pts = multiples(g, curve_a=a, p=p, count=SIZE)
        for axis in (0, 1):
            k = np.array([q[axis] % lp.N for q in pts], dtype=np.int64)
            out[f"y2 = x3 {a:+d}x {b:+d} mod {p} {'xy'[axis]}"] = np.resize(k, SIZE)
    return out


def _work(item: tuple) -> list[tuple]:
    i, c, cn, ks = item
    real, null = search(c=c, keys=ks, model=d2.MODEL), search(c=cn, keys=ks, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Check 2G on secp256k1, plant controls on four streams, then search the heads."""
    two = multiples((GX, GY), curve_a=0, p=FIELD, count=2)[1][0]
    if not two == 0xC6047F9441ED7D6D3045406E95C07CD85C778E4B8CEF3CA7ABAC09B95C709EE5:
        raise ValueError(
            "failed check: two == 89565891926547004231252920425935692360644145829622209833684329913297188986597"
        )
    ks = streams()
    print(f"python {sys.version.split()[0]}; streams {len(ks)}; shortest {min(map(len, ks.values()))}", flush=True)
    rng = np.random.default_rng(429)
    names = list(ks)
    best = -99.0
    for name in (names[0], names[1], names[4], names[-1]):
        k = ks[name]
        runs = []
        print(f"{name}: ioc {lp.ioc(k):.3f}, head {k[:10].tolist()}", flush=True)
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
    k1.report(label=f"#429 elliptic-curve multiples ({len(rows)} searches)", rows=rows, ctrl=best)


if __name__ == "__main__":
    main()
