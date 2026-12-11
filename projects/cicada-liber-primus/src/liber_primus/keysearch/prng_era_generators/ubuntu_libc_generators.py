"""Roadmap #006.2, second half: glibc rand, PHP 5.3 mt_rand, Python 2.7 str-seeded random and bash 4.2 $RANDOM,
unchecked on macOS. Each must match its reference in Docker image `lp-ubuntu1204` on 100 seeds; Perl drand48 is
rechecked under 5.14. Seeds, decryption, shared rule and trials clause as in #006.2.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.ubuntu_libc_generators
"""

import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators.era_prngs_book_seeds import CHECK, NKEY, drand48
from liber_primus.keysearch.prng_era_generators.era_prngs_book_seeds import seeds as numbers
from liber_primus.keysearch.shared_engines.hash_derived_keys import CIPHERS, HEAD, HIT, MODEL, best_over, plain
from liber_primus.keysearch.shared_engines.hash_derived_keys import seeds as phrases

IMAGE = "lp-ubuntu1204"
M32 = 0xFFFFFFFF
REF = r"""
import ctypes, random, sys
libc = ctypes.CDLL("libc.so.6")
ints, strs = sys.argv[1].split(","), sys.stdin.read().split()
for s in ints:
    libc.srand(ctypes.c_uint(int(s))); print(" ".join(str(libc.rand() % 29) for _ in range(20)))
for h in strs:
    random.seed(h.decode("hex")); print(" ".join(str(int(random.random() * 29)) for _ in range(20)))
"""
PHP = 'foreach (array_slice($argv, 1) as $s) { mt_srand((int)$s); $a = array(); $b = array(); for ($i = 0; $i < 20; $i++) { $a[] = mt_rand(0, 28); } mt_srand((int)$s); for ($i = 0; $i < 20; $i++) { $b[] = mt_rand() % 29; } echo implode(" ", $a), "|", implode(" ", $b), "\n"; }'


def glibc_rand(seed: int, *, n: int) -> list[int]:
    """glibc 2.15 srand/rand (TYPE_3): Schrage-seeded additive feedback r[i] = r[i-31] + r[i-3], first 310 dropped."""
    w = seed & M32 or 1
    w = w - (1 << 32) if w >= 1 << 31 else w
    r = [w]
    for _ in range(30):
        hi, lo = int(r[-1] / 127773), r[-1] - int(r[-1] / 127773) * 127773
        w = 16807 * lo - 2836 * hi
        r.append(w + 2147483647 if w < 0 else w)
    r = [x & M32 for x in r] + [x & M32 for x in r[:3]]
    out = []
    while len(out) < n:
        r.append((r[-31] + r[-3]) & M32)
        if len(r) > 344:
            out.append(r[-1] >> 1)
    return out


def php_mt(seed: int, *, n: int) -> list[int]:
    """PHP 5.3 mt_rand() before 7.1's fix: the twist takes loBit(u), not loBit(v); outputs are tempered >> 1."""
    s = [seed & M32]
    for i in range(1, 624):
        s.append((1812433253 * (s[-1] ^ (s[-1] >> 30)) + i) & M32)
    out = []
    while len(out) < n:
        t = s[:]
        for i in range(624):
            u, v, m = t[i], t[(i + 1) % 624] if i < 623 else t[0], t[(i + 397) % 624]
            t[i] = m ^ (((u & 0x80000000) | (v & 0x7FFFFFFF)) >> 1) ^ (-(u & 1) & 0x9908B0DF)
        s = t
        for y in s:
            y ^= y >> 11
            y ^= (y << 7) & 0x9D2C5680
            y ^= (y << 15) & 0xEFC60000
            out.append(((y ^ (y >> 18)) & M32) >> 1)
    return out[:n]


def py2_str(seed: bytes, *, n: int) -> list[float]:
    """Python 2.7.3 random.seed(str): MT seeded by the unsigned 64-bit str hash (hash randomisation off by default)."""
    x = seed[0] << 7 if seed else 0
    for c in seed:
        x = ((1000003 * x) ^ c) & (2**64 - 1)
    x ^= len(seed)
    if x == 2**64 - 1:
        x -= 1
    r = random.Random(x)
    return [r.random() for _ in range(n)]


def bash42(seed: int, *, n: int) -> list[int]:
    """bash 4.2 brand(): Park-Miller on an unsigned long without the < 0 fix-up, zero reseeded, repeats redrawn."""
    r, out = seed & (2**64 - 1), [0]
    while len(out) <= n:
        r = r or 123459876
        r = (16807 * (r % 127773) - 2836 * (r // 127773)) & (2**64 - 1)
        if r & 32767 != out[-1]:
            out.append(r & 32767)
    return out[1:]


def php_range(v: int) -> int:
    """Return PHP's mt_rand(0, 28) range scaling of a 31-bit value."""
    return int(29.0 * (v / 2147483648.0))


def docker(*args: str, stdin: str = "") -> list[str]:
    """Run a command in the lp-ubuntu1204 image and return its stdout lines."""
    return subprocess.run(
        ["docker", "run", "--rm", "-i", "--platform", "linux/amd64", IMAGE, *args],
        input=stdin,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.splitlines()


def verify() -> None:
    """Compare each generator port with its reference in the Ubuntu 12.04 image and print matches."""
    ints = [s * 7919 + 1 for s in range(CHECK)] + [0, 2**31 + 5, M32]
    strs = sorted(phrases())[:CHECK]
    ref = docker("python", "-c", REF, ",".join(map(str, ints)), stdin="\n".join(s.hex() for s in strs))
    ok = sum(ref[i].split() == [str(v % 29) for v in glibc_rand(seed=s, n=20)] for i, s in enumerate(ints))
    print(f"glibc_rand vs EGLIBC 2.15 srand/rand % 29: {ok} of {len(ints)} seeds match on 20 draws (0, 2^31+5, 2^32-1)")
    ref = ref[len(ints) :]
    ok = sum(ref[i].split() == [str(int(r * 29)) for r in py2_str(seed=s, n=20)] for i, s in enumerate(strs))
    print(f"py2_str vs Python 2.7.3 random.seed(str): {ok} of {len(strs)} in-book phrases match on 20 draws")
    ref = docker("php", "-r", PHP, *map(str, ints))
    ok = sum(
        ref[i]
        == " ".join(str(php_range(v)) for v in php_mt(seed=s, n=20))
        + "|"
        + " ".join(str(v % 29) for v in php_mt(seed=s, n=20))
        for i, s in enumerate(ints)
    )
    print(f"php_mt vs PHP 5.3.10 mt_rand(0, 28) and mt_rand() % 29: {ok} of {len(ints)} seeds match on 20 draws")
    perl = 'for $s (@ARGV) { srand($s); print join(" ", map { int(rand(29)) } 1..20), "\\n" }'
    ref = docker("perl", "-e", perl, *map(str, ints[:CHECK]))
    ok = sum(ref[i].split() == [str(int(r * 29)) for r in drand48(seed=s, n=20)] for i, s in enumerate(ints[:CHECK]))
    print(f"E2's drand48 vs Perl 5.14 on Linux: {ok} of {CHECK} seeds match")
    loop = 'for s in "$@"; do RANDOM=$s; for i in $(seq 20); do printf "%s " $RANDOM; done; echo; done'
    ref = docker("bash", "-c", loop, "x", *map(str, ints[:CHECK]))
    ok = sum(ref[i].split() == [str(v) for v in bash42(seed=s, n=20)] for i, s in enumerate(ints[:CHECK]))
    print(f"bash42 vs bash 4.2 $RANDOM: {ok} of {CHECK} seeds match on 20 draws")


def keys(seed: int | bytes):
    """Yield the key lists the era generators give an integer or phrase seed."""
    if isinstance(seed, bytes):
        yield "python2 str int(random()*29)", [int(r * 29) for r in py2_str(seed=seed, n=NKEY)]
        return
    yield "glibc rand() % 29", [v % 29 for v in glibc_rand(seed=seed, n=NKEY)]
    mt = php_mt(seed=seed, n=NKEY)
    yield "php mt_rand(0, 28)", [php_range(v) for v in mt]
    yield "php mt_rand() % 29", [v % 29 for v in mt]
    yield "bash 4.2 $RANDOM % 29", [v % 29 for v in bash42(seed=seed, n=NKEY)]


def work(seed: int | bytes) -> list[tuple]:
    """Search every key form for a seed against each segment and its permuted copy."""
    out = []
    for name, k in keys(seed=seed):
        for i, c, cn in CIPHERS:
            sc, desc = best_over(c, k=k, model=MODEL)
            scn, _ = best_over(cn, k=k, model=MODEL)
            out.append((sc, scn, seed if isinstance(seed, int) else seed[:40], name, i, desc))
    return out


def main() -> None:
    """Verify the ports, run a planted control, then search every seed."""
    verify()
    sd: list[int | bytes] = [*numbers(), *sorted(phrases())]
    print(f"python {sys.version.split()[0]}; seeds {len(sd)} (int {len(numbers())}); segments {len(CIPHERS)}")
    ctrl_model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    k = dict(keys(seed=3301))["php mt_rand(0, 28)"]
    out, j = [], 5
    for pr in plain[3][:HEAD]:
        c = (pr + k[j]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + k[j]) % lp.N
            j += 1
        out.append(c)
    sc, desc = best_over(out, k=k, model=ctrl_model)
    print(f"control: segment 4 under php mt_srand(3301) at offset 5 → {sc:.3f} ({desc[:22]}); hit: {sc >= HIT}")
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
