"""Round #333: Java `new Random(phrase.hashCode())` with `nextInt(29)`, and PHP `mt_srand(crc32(phrase))` with
`mt_rand(0, 28)` under PHP 7.1+ and PHP 5's twist, on #324's seeds, through #324's prefilter and skip beam.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.java_php_generators
"""

import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from liber_primus.keysearch.prng_era_generators.python_seed_streams import INTS, LENGTH, search
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.primorial_keystream import HELD, PLAIN

M48, M32 = (1 << 48) - 1, (1 << 32) - 1
JAVA = """import java.util.*;
public class R { public static void main(String[] a) { Scanner s = new Scanner(System.in);
  while (s.hasNextLong()) { Random r = new Random(s.nextLong()); StringBuilder b = new StringBuilder();
    for (int i = 0; i < 20; i++) b.append(r.nextInt(29)).append(' '); System.out.println(b.toString().trim()); } } }
"""


def signed(x: int, bits: int) -> int:
    """Reinterpret x as a two's-complement signed integer of the given width."""
    x &= (1 << bits) - 1
    return x - (1 << bits) if x >> (bits - 1) else x


def hashcode(s: str) -> int:
    """Return Java's String.hashCode of s as a signed 32-bit value."""
    h = 0
    for j in range(0, len(b := s.encode("utf-16-le")), 2):
        h = (31 * h + int.from_bytes(b[j : j + 2], "little")) & M32
    return signed(x=h, bits=32)


def java(seed: int, n: int) -> list[int]:
    """Return n values of Java's Random.nextInt(29) for a seed."""
    st, out = (seed ^ 0x5DEECE66D) & M48, []
    while len(out) < n:
        st = (st * 0x5DEECE66D + 0xB) & M48
        u = st >> 17
        r = u % 29
        if signed(x=u - r + 28, bits=32) >= 0:
            out.append(r)
    return out


def mt(seed: int, n: int, old: bool) -> list[int]:
    """Return n raw Mersenne Twister outputs, with the PHP 5 or PHP 7.1 twist."""
    s = [seed & M32]
    for i in range(1, 624):
        s.append((1812433253 * (s[-1] ^ (s[-1] >> 30)) + i) & M32)
    out = []
    while len(out) < n:
        for i in range(624):
            u, v = s[i], s[(i + 1) % 624]
            y = (u & 0x80000000) | (v & 0x7FFFFFFF)
            s[i] = s[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if (u if old else v) & 1 else 0)
        for y in s:
            y ^= y >> 11
            y ^= (y << 7) & 0x9D2C5680
            y ^= (y << 15) & 0xEFC60000
            out.append(y ^ (y >> 18))
    return out[:n]


def php(seed: int, old: bool) -> list[int]:
    """Return the PHP mt_rand(0, 28) key stream for a seed, by the old or new range rule."""
    raw = mt(seed=seed, n=4 * LENGTH, old=old)
    if old:
        return [int(29.0 * ((x >> 1) / 2147483648.0)) for x in raw[:LENGTH]]
    return [x % 29 for x in raw if x <= M32 - M32 % 29 - 1][:LENGTH]


def text(seed: bytes) -> str:
    """Decode a seed as UTF-8, falling back to Latin-1."""
    try:
        return seed.decode("utf-8")
    except UnicodeDecodeError:
        return seed.decode("latin-1")


def keys() -> tuple[list[str], np.ndarray]:
    """Return the names and key array for every seed under Java, PHP 7 and PHP 5."""
    names, ks = [], []
    for seed in [*d2.seeds(), *INTS]:
        if isinstance(seed, bytes):
            js, ps = hashcode(s=text(seed=seed)), zlib.crc32(seed)
        else:
            js, ps = signed(x=seed, bits=64), seed & M32
        label = str(seed)[:40]
        for gen, k in (("java", java(seed=js, n=LENGTH)), ("php7", php(seed=ps, old=False))):
            names.append(f"{label} {gen}")
            ks.append(k)
        names.append(f"{label} php5")
        ks.append(php(seed=ps, old=True))
    return names, np.array(ks, dtype=np.int64)


def checks() -> tuple[bool, bool]:
    """Check the Java and PHP 7 ports against the reference runtime and numpy."""
    seeds = [hashcode(s=s) for s in ("DIVINITY", "3301", "cicada")] + list(range(-48, 49))[:97]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "R.java").write_text(JAVA)
        res = subprocess.run(
            ["java", str(Path(d) / "R.java")],
            input=" ".join(map(str, seeds)),
            capture_output=True,
            text=True,
            check=True,
        )
    ref = [list(map(int, ln.split())) for ln in res.stdout.splitlines()]
    jok = len(ref) == 100 and all(java(seed=s, n=20) == r for s, r in zip(seeds, ref, strict=True))
    pok = all(
        mt(seed=s, n=700, old=False) == np.random.RandomState(s).randint(0, 2**32, 700, dtype=np.uint32).tolist()
        for s in (0, 1, 5489, 3301, 0xFFFFFFFF)
    )
    return jok, pok


def _work(item: tuple[int, list[int], list[int]]) -> tuple:
    i, c, cn = item
    names, ks = keys()
    r, n = search(c=c, names=names, ks=ks, model=d2.MODEL), search(c=cn, names=names, ks=ks, model=d2.MODEL)
    return (r[0], n[0], "java and php seeds", i, r[1])


def main() -> None:
    """Check the ports, run the planted control, then search the heads and copies."""
    jok, pok = checks()
    names, ks = keys()
    plant = k1.encipher(plain=PLAIN[3][: d2.HEAD], k=np.array(java(seed=hashcode(s="DIVINITY"), n=LENGTH)), off=0)
    ctrl = search(c=plant, names=names, ks=ks, model=HELD)[0]
    print(f"python {sys.version.split()[0]}; keys {len(names)}; java check {jok}; php7 check {pok}; php5 unchecked")
    print(f"   control {ctrl:.3f}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(_work, [(i, list(c), list(cn)) for i, c, cn in d2.CIPHERS]))
    k1.report(label=f"#333 Java and PHP seeded keys, skip rule ({len(rows)} heads)", rows=rows, ctrl=ctrl)


if __name__ == "__main__":
    main()
