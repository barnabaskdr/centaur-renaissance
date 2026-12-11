"""Roadmap #006.2: 2014-era pseudo-random keystreams seeded by in-book numbers, decrypted as in #004.2 (skip-aware
beam, offsets 0-31, both signs); a redraw is a skip. Each generator first matches a reference build on 100 seeds;
glibc rand, PHP mt_rand and Python 2 str seeding have no reference here and are not run.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.era_prngs_book_seeds
"""

import random
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.book_number_keys import gp_word_sums
from liber_primus.keysearch.shared_engines.hash_derived_keys import CIPHERS, HEAD, HIT, MODEL, OFFSETS, best_over, plain

NKEY = 4 * (HEAD + OFFSETS) + 64
CHECK = 100
JAVA = """
public class R { public static void main(String[] a) {
  for (int s = 0; s < %d; s++) { java.util.Random r = new java.util.Random(s * 7919L + 1);
    StringBuilder b = new StringBuilder(); for (int i = 0; i < 20; i++) b.append(r.nextInt(29)).append(' ');
    System.out.println(b); } } }
"""


def drand48(seed: int, *, n: int) -> list[float]:
    """Perl's srand/rand: srand48 state (seed << 16) + 0x330E, x = 0x5DEECE66D x + 11 mod 2^48."""
    x = ((seed & 0xFFFFFFFF) << 16) + 0x330E
    out = []
    for _ in range(n):
        x = (0x5DEECE66D * x + 0xB) % (1 << 48)
        out.append(x / (1 << 48))
    return out


def java_ints(seed: int, *, n: int) -> list[int]:
    """Return n values of Java's nextInt(29) after seeding the 48-bit generator."""
    x = (seed ^ 0x5DEECE66D) & ((1 << 48) - 1)
    out = []
    while len(out) < n:
        x = (x * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
        bits = x >> 17
        val = bits % 29
        if bits - val + 28 < (1 << 31):
            out.append(val)
    return out


def bash_random(seed: int, *, n: int) -> list[int]:
    """bash 3.2-4.x brand(): rseed = rseed * 1103515245 + 12345, value (rseed >> 16) & 32767."""
    x = seed & 0xFFFFFFFF
    out = []
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0xFFFFFFFF
        out.append((x >> 16) & 32767)
    return out


def py2_random(seed: int, *, n: int) -> list[float]:
    """Python 2.7 seeded with an int: the same MT19937 init_by_array and 53-bit random() as CPython 3."""
    r = random.Random(seed)
    return [r.random() for _ in range(n)]


def verify() -> None:
    """Compare the drand48 port with Perl's srand and rand on CHECK seeds."""
    seeds = [s * 7919 + 1 for s in range(CHECK)]
    perl = subprocess.run(
        [
            "perl",
            "-e",
            'for $s (@ARGV) { srand($s); print join(" ", map { int(rand(29)) } 1..20), "\\n" }',
            *map(str, seeds),
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout.split("\n")
    ok = sum(perl[i].split() == [str(int(r * 29)) for r in drand48(seed=s, n=20)] for i, s in enumerate(seeds))
    print(f"drand48 vs perl {sys.platform} srand/rand: {ok} of {CHECK} seeds match on 20 draws")
    bash = [
        subprocess.run(
            ["/bin/bash", "-c", f'RANDOM={s}; for i in $(seq 20); do printf "%s " $RANDOM; done'],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.split()
        for s in seeds
    ]
    ok = sum(b == [str(v) for v in bash_random(seed=s, n=20)] for b, s in zip(bash, seeds, strict=True))
    print(f"bash_random vs /bin/bash 3.2 $RANDOM: {ok} of {CHECK} seeds match on 20 draws (Ubuntu 12.04 ran bash 4.2)")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "R.java"
        src.write_text(JAVA % CHECK)
        java = subprocess.run(["java", str(src)], capture_output=True, check=True, text=True).stdout.split("\n")
    ok = sum(java[i].split() == [str(v) for v in java_ints(seed=s, n=20)] for i, s in enumerate(seeds))
    print(f"java_ints vs java.util.Random.nextInt(29): {ok} of {CHECK} seeds match on 20 draws")
    print("py2_random is CPython's own MT19937, used directly; its int-seed path is unchanged from 2.7")
    print("not run (no reference build here): glibc rand/random, PHP 5 mt_rand, Python 2 str seeds")


def seeds() -> list[int]:
    """Return the sorted in-book seeds, Gematria word sums and the long prime constant."""
    book = {3301, 1033, 761, 167, 1231507051321, 845145127, 1595277641, 0, 1, 29, 56, 57, 58, 74, 2012, 2013, 2014}
    ps = "1041279065891998535982789873959431895640442510695567564373922695237268242385295908173"
    ps += "9834390370374475764863415203423499357108713631"
    return sorted(book | set(gp_word_sums()) | {int(ps), int(ps) % (1 << 32)})


def keys(seed: int):
    """Yield the key lists the four era generators give a seed."""
    yield "perl int(rand(29))", [int(r * 29) for r in drand48(seed=seed, n=NKEY)]
    yield "java nextInt(29)", java_ints(seed=seed, n=NKEY)
    yield "bash $RANDOM % 29", [v % 29 for v in bash_random(seed=seed, n=NKEY)]
    yield "python2 int(random()*29)", [int(r * 29) for r in py2_random(seed=seed, n=NKEY)]


def work(seed: int) -> list[tuple]:
    """Search every key form for a seed against each segment and its permuted copy."""
    out = []
    for name, k in keys(seed=seed):
        for i, c, cn in CIPHERS:
            sc, desc = best_over(c, k=k, model=MODEL)
            scn, _ = best_over(cn, k=k, model=MODEL)
            out.append((sc, scn, seed, name, i, desc))
    return out


def main() -> None:
    """Verify the generators, run a planted control, then search every seed."""
    verify()
    sd = seeds()
    print(f"python {sys.version.split()[0]}; in-book seeds {len(sd)}; generators 4; segments {len(CIPHERS)}")
    ctrl_model = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    k = dict(keys(seed=3301))["perl int(rand(29))"]
    out, j = [], 5
    for pr in plain[3][:HEAD]:
        c = (pr + k[j]) % lp.N
        j += 1
        if out and c == out[-1] and avoid.RNG.random() < 0.81:
            c = (pr + k[j]) % lp.N
            j += 1
        out.append(c)
    sc, desc = best_over(out, k=k, model=ctrl_model)
    print(f"control: segment 4 under perl srand(3301) at offset 5 → {sc:.3f} ({desc[:22]}); hit: {sc >= HIT}")
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(work, sd) for r in rs]
    real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(
        f"decryptions {len(rows)}: real max {real.max():.3f}, null max {null.max():.3f}; real hits "
        f"{int((real >= HIT).sum())}, null hits {int((null >= HIT).sum())}; trials clause: {real.max() > null.max()}"
    )
    for r in sorted(rows, reverse=True)[:5]:
        print(f"   {r[0]:.3f} (null {r[1]:.3f}) seed {r[2]} {r[3]} segment {r[4]} {r[5]}")


if __name__ == "__main__":
    main()
