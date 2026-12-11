"""Round #562: Perl CPAN generators: Math::Random::MT 1.17 (init_genrand), Math::Random::ISAAC 1.004 and
Math::Prime::Util 0.75's srand (ChaCha20), each checked on its own test vectors, at #006.2's in-book seeds through
#004.2's skip beam; MT over every 32-bit seed through #212's sweep. Stages: control, book, sweep (SWEEP_PART i/16).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_era_generators.perl_cpan_generators
"""

import os
import random
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.prng_sweeps import seed_sweep_cost as r211
from liber_primus.keysearch.prng_sweeps import seed_sweep_drand_glibc as r212
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

N, PARTS, W32 = lp.N, 16, 0xFFFFFFFF
NKEY = 4 * (d2.HEAD + d2.OFFSETS) + 64
CPAN = lp.RAW / "cpan"
U32 = np.uint32


@njit(cache=True)
def _mt_kernel(seeds: np.ndarray, n: int) -> np.ndarray:
    w = min(624, n + 398)
    out = np.empty((len(seeds), n), dtype=np.uint32)
    mt = np.empty(w, dtype=np.uint32)
    for s in range(len(seeds)):
        mt[0] = np.uint32(seeds[s] & 0xFFFFFFFF)
        for i in range(1, w):
            p = mt[i - 1]
            mt[i] = np.uint32(1812433253) * (p ^ (p >> np.uint32(30))) + np.uint32(i)
        for kk in range(n):
            y = (mt[kk] & np.uint32(0x80000000)) | (mt[kk + 1] & np.uint32(0x7FFFFFFF))
            src = mt[kk + 397] if kk < 227 else mt[kk - 227]
            v = src ^ (y >> np.uint32(1))
            if y & np.uint32(1):
                v ^= np.uint32(0x9908B0DF)
            mt[kk] = v
            v ^= v >> np.uint32(11)
            v ^= (v << np.uint32(7)) & np.uint32(0x9D2C5680)
            v ^= (v << np.uint32(15)) & np.uint32(0xEFC60000)
            out[s, kk] = v ^ (v >> np.uint32(18))
    return out


def mt_words(seeds: np.ndarray, *, n: int) -> np.ndarray:
    """MT19937 genirand after init_genrand(seed & 0xffffffff), n < 624 outputs per seed."""
    return _mt_kernel(seeds.astype(np.int64), n=n)


@njit(cache=True)
def _prefilter_kernel(c: np.ndarray, k: np.ndarray, lt: np.ndarray) -> np.ndarray:
    m, n = k.shape
    out = np.empty(m)
    for r in range(m):
        best = -1e300
        for sign in (1, -1):
            t = 0.0
            for j in range(n - 2):
                a, b, d = (
                    (c[j] - sign * k[r, j]) % 29,
                    (c[j + 1] - sign * k[r, j + 1]) % 29,
                    (c[j + 2] - sign * k[r, j + 2]) % 29,
                )
                t += lt[a, b, d]
            best = max(best, t / (n - 2))
        out[r] = best
    return out


def prefilter(c: np.ndarray, k: np.ndarray, model: lp.NGram) -> np.ndarray:
    """r211.prefilter compiled: the better sign's mean trigram log-probability per key row."""
    return _prefilter_kernel(np.asarray(c, dtype=np.int64), k=k.astype(np.int64), lt=model.lt)


def mt_long(seed: int, *, n: int) -> list[int]:
    """Any length, through CPython's own MT19937 twist and tempering from init_genrand's state."""
    st = [seed & W32]
    for i in range(1, 624):
        st.append((1812433253 * (st[-1] ^ (st[-1] >> 30)) + i) & W32)
    g = random.Random()
    g.setstate((3, (*st, 624), None))
    return [g.getrandbits(32) for _ in range(n)]


def mt_rand(seeds: np.ndarray, n: int) -> np.ndarray:
    """int($gen->rand(29)): rand is irand / 2^32 in _mt.c."""
    return ((mt_words(seeds, n=n).astype(np.uint64) * np.uint64(N)) >> np.uint64(32)).astype(np.int64)


def mt_irand(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return the vectorised MT irand outputs mod 29 for each seed."""
    return (mt_words(seeds, n=n) % U32(N)).astype(np.int64)


def isaac(seed: list[int], *, n: int) -> list[int]:
    """Math::Random::ISAAC::PP: seed words fill randrsl (zero-padded), randinit(1), outputs read from slot 255 down."""
    rsl = [s & W32 for s in seed] + [0] * (256 - len(seed))
    mem, a, b, c = [0] * 256, 0, 0, 0
    g = [0x9E3779B9] * 8

    def mix(x: list[int]) -> None:
        for i, (sh, left) in enumerate(((11, 1), (2, 0), (8, 1), (16, 0), (10, 1), (4, 0), (8, 1), (9, 0))):
            x[i] ^= (x[(i + 1) % 8] << sh) & W32 if left else x[(i + 1) % 8] >> sh
            x[(i + 3) % 8] = (x[(i + 3) % 8] + x[i]) & W32
            x[(i + 1) % 8] = (x[(i + 1) % 8] + x[(i + 2) % 8]) & W32

    for _ in range(4):
        mix(g)
    for src in (rsl, mem):
        for i in range(0, 256, 8):
            g = [(g[j] + src[i + j]) & W32 for j in range(8)]
            mix(g)
            mem[i : i + 8] = g
    out: list[int] = []
    while len(out) < n:
        c = (c + 1) & W32
        b = (b + c) & W32
        for i in range(256):
            x = mem[i]
            sh = (a << 13, a >> 6, a << 2, a >> 16)[i % 4]
            a = ((a ^ sh) & W32) + mem[(i + 128) % 256] & W32
            mem[i] = y = (mem[(x >> 2) & 255] + a + b) & W32
            rsl[i] = b = (mem[(y >> 10) & 255] + x) & W32
        out += rsl[::-1]
    return out[:n]


def _chacha_block(s: list[int]) -> list[int]:
    x = list(s)

    def qr(a: int, b: int, c: int, d: int) -> None:
        for p, q, r, k in ((a, b, d, 16), (c, d, b, 12), (a, b, d, 8), (c, d, b, 7)):
            x[p] = (x[p] + x[q]) & W32
            v = x[r] ^ x[p]
            x[r] = ((v << k) | (v >> (32 - k))) & W32

    for _ in range(10):
        for t in ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15)):
            qr(*t)
        for t in ((0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)):
            qr(*t)
    return [(x[i] + s[i]) & W32 for i in range(16)]


def mpu_words(seed: int, *, n: int) -> list[int]:
    """Math::Prime::Util srand(UV): 4 or 8 little-endian seed bytes, PCG-expanded to 40, as ChaCha20 key and nonce."""
    seed &= (1 << 64) - 1
    nb = 4 if seed <= W32 else 8
    words = [seed & W32, seed >> 32 if nb == 8 else 0, 0, 0]
    st = [0, ((words[1] << 1) | 1) & W32]

    def nxt() -> int:
        old = st[0]
        st[0] = (st[0] * 747796405 + st[1]) & W32
        word = (((old >> ((old >> 28) + 4)) ^ old) * 277803737) & W32
        return (word >> 22) ^ word

    nxt()
    st[0] = (st[0] + words[0]) & W32
    for v in (words[2], words[3]):
        nxt()
        st[0] ^= v
    nxt()
    key = words[: nb // 4] + [nxt() for _ in range(10 - nb // 4)]
    s = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574, *key[:8], 0, 0, *key[8:]]
    out: list[int] = []
    while len(out) < n:
        out += _chacha_block(s)
        s[12] = (s[12] + 1) & W32
    return out[:n]


def mpu_urandomm(words: list[int]) -> list[int]:
    """urandomm32: reject r below 2^32 mod 29, then r mod 29."""
    rmin = (1 << 32) % N
    return [w % N for w in words if w >= rmin]


def verify() -> dict[str, bool]:
    """Check each generator against the reference vectors in its CPAN distribution."""
    t = (CPAN / "Math-Random-ISAAC-1.004" / "t" / "02sequence.t").read_text()
    ref = [int(v) for v in re.findall(r"\d+", t[t.index("@results") : t.index(");")])]
    m = mt_words(np.array([5489]), n=4)[0]
    sd = np.arange(100, dtype=np.int64) * 104729 + 3301
    vec = (mt_words(sd, n=r212.KLEN) == np.array([mt_long(int(x), n=r212.KLEN) for x in sd])).all()
    mpu15 = mpu_words(15, n=1)[0].to_bytes(4, "little").hex()
    return {
        "MT 5489 (t/1.t)": bool(abs(m[0] / 2**32 - 0.814723691903055) < 1e-12 and m[2] == 3890346734),
        "MT vectorised = CPython's twist, 100 seeds": bool(vec),
        "ISAAC zero seed (t/02sequence.t)": isaac([], n=len(ref)) == ref,
        "MPU srand(42) irand, srand(15) bytes (t/34-random.t)": mpu_words(42, n=1)[0] == 445265827
        and mpu15 == "546d6108",
    }


def book_keys(seed: int) -> list[tuple[str, list[int]]]:
    """Return the six named key lists the three CPAN generators give an in-book seed."""
    ml = mt_long(seed, n=NKEY)
    iw, mw = isaac([seed & W32], n=NKEY + 64), mpu_words(seed, n=NKEY + 64)
    return [
        ("MT int(rand(29))", [v * N >> 32 for v in ml]),
        ("MT irand % 29", [v % N for v in ml]),
        ("ISAAC int(rand()*29)", [int(v / W32 * N) for v in iw][:NKEY]),
        ("ISAAC irand % 29", [v % N for v in iw][:NKEY]),
        ("MPU urandomm(29)", mpu_urandomm(mw)[:NKEY]),
        ("MPU irand % 29", [v % N for v in mw][:NKEY]),
    ]


def book_work(seed: int) -> list[tuple]:
    """Search every key form for a seed against each segment and its permuted copy."""
    out = []
    for name, k in book_keys(seed):
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, seed, name, i, desc))
    return out


r211.GENERATORS.clear()
r211.GENERATORS.update({"MT int(rand(29))": mt_rand, "MT irand % 29": mt_irand})
r211.verify = lambda: verify()  # ty: ignore[invalid-assignment]  # deliberate override: this round's references
r211.prefilter = prefilter  # ty: ignore[invalid-assignment]  # deliberate override: the compiled prefilter
r212.SPAN = (1 << 32) // PARTS  # ty: ignore[invalid-assignment]  # ty infers #212's own value as a literal


def power() -> None:
    """Addendum after the sweep: each plant's true-seed prefilter score against a part's cut, from 2^22 random seeds."""
    rng, n = np.random.default_rng(562), 40
    for name, gen in r211.GENERATORS.items():
        seeds = rng.integers(1 << 32, size=n)
        keys = gen(seeds, r212.KLEN)
        cs = [np.array(k1.encipher(plain=r212.PLAIN[3][: d2.HEAD], k=k, off=0)) for k in keys]
        free = [
            bool((c[: r211.PRE] == (np.array(r212.PLAIN[3][: r211.PRE]) + k[: r211.PRE]) % N).all())
            for c, k in zip(cs, keys, strict=True)
        ]
        true = [prefilter(c[: r211.PRE], k[None, : r211.PRE], r212.HELD)[0] for c, k in zip(cs, keys, strict=True)]
        null = [[] for _ in cs]
        for _b in range(64):
            k = gen(rng.integers(1 << 32, size=r211.BATCH), r211.PRE)
            for j, c in enumerate(cs):
                null[j].append(np.sort(prefilter(c[: r211.PRE], k, r212.HELD))[-512:])
        for rank, label in ((256, "this round's cut (2^28 seeds a part)"), (512, "#212's cut (2^27 seeds a part)")):
            cut = [np.sort(np.concatenate(v))[-rank] for v in null]
            kept = [t > x for t, x in zip(true, cut, strict=True)]
            nf = sum(free)
            kf = sum(kp for kp, f in zip(kept, free, strict=True) if f)
            ks = sum(kp for kp, f in zip(kept, free, strict=True) if not f)
            print(
                f"{name}, {label}: kept {sum(kept)} of {n}; skip-free prefixes {kf} of {nf}, skipped {ks} of {n - nf}",
                flush=True,
            )


def main() -> None:
    """Verify the references, then run the STAGE (control, book or sweep)."""
    stage = os.environ["STAGE"]
    print(f"references: {verify()}", flush=True)
    seeds = sorted({*e2.seeds()})
    if stage == "control":
        held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
        for name, k in book_keys(3301):
            c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=np.array(k), off=5)
            sc, desc = d2.best_over(c, k=k, model=held)
            print(f"control {name} seed 3301 at offset 5: {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}", flush=True)
        return
    rules_clean("562")
    if stage == "book":
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows = [r for rs in pool.map(book_work, seeds) for r in rs]
        real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        print(f"seeds {len(seeds)}; decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}")
        for r in sorted(rows, key=lambda r: -r[0])[:5]:
            print(f"  {r[0]:.3f} seg {r[4]} seed {r[2]} {r[3]} {r[5]}", flush=True)
    elif stage == "power":
        power()
    elif stage == "sweep":
        r212.main()


if __name__ == "__main__":
    main()
