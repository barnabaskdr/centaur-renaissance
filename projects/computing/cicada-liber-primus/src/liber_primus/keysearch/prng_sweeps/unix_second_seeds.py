"""Roadmap #074.1: 2014 Ubuntu generators seeded with every Unix second of the LP2 preparation window, vectorised over
seeds, prefiltered on a no-skip 24-rune decryption and the best seeds decrypted by #004.2's skip beam, with
controls.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.unix_second_seeds
"""

import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.prng_era_generators import ubuntu_libc_generators as e2b
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import skip_key_decoder as bs

START, END = 1_385_856_000, 1_392_084_000
PRE = 24
TOP = 100
BATCH = 25_000
CONTROLS = 40
CHECK = 100
M32, M48 = 0xFFFFFFFF, (1 << 48) - 1
STREAMS = (
    "perl int(rand(29))",
    "glibc rand() % 29",
    "php rand(0, 28)",
    "python2 int(random()*29)",
    "php mt_rand(0, 28)",
    "php mt_rand() % 29",
)


def drand48(t: np.ndarray, *, n: int) -> np.ndarray:
    """Return Perl 5.14's rand() draws in [0, 1) per seed, as (seeds, n)."""
    x = ((t.astype(np.uint64) & M32) << np.uint64(16)) + np.uint64(0x330E)
    a = np.uint64(0x5DEECE66D)
    out = np.empty((len(t), n))
    for i in range(n):
        lo, hi = x & np.uint64(0xFFFFFF), x >> np.uint64(24)
        x = (a * lo + (((a * hi) & np.uint64(0xFFFFFF)) << np.uint64(24)) + np.uint64(0xB)) & np.uint64(M48)
        out[:, i] = x.astype(np.float64) / float(1 << 48)
    return out


def glibc(t: np.ndarray, n: int) -> np.ndarray:
    """Return glibc 2.15 rand() outputs per seed for positive seeds below 2^31."""
    r = np.empty((len(t), 34 + 310 + n), np.int64)
    r[:, 0] = t
    for i in range(1, 31):
        r[:, i] = (16807 * r[:, i - 1]) % 2147483647
    r[:, 31:34] = r[:, 0:3]
    for i in range(34, r.shape[1]):
        r[:, i] = (r[:, i - 31] + r[:, i - 3]) & M32
    return r[:, 344 : 344 + n] >> 1


def _temper(y: np.ndarray) -> np.ndarray:
    y = y ^ (y >> np.uint64(11))
    y = y ^ ((y << np.uint64(7)) & np.uint64(0x9D2C5680))
    y = y ^ ((y << np.uint64(15)) & np.uint64(0xEFC60000))
    return (y ^ (y >> np.uint64(18))) & np.uint64(M32)


def _genrand(mt: np.ndarray, *, n: int, php: bool) -> np.ndarray:
    out = np.empty((n, mt.shape[1]), np.uint64)
    for i in range(n):
        u, v, m = mt[i], mt[i + 1], mt[i + 397]
        y = (u & np.uint64(0x80000000)) | (v & np.uint64(0x7FFFFFFF))
        low = (u if php else v) & np.uint64(1)
        out[i] = _temper(m ^ (y >> np.uint64(1)) ^ (low * np.uint64(0x9908B0DF)))
    return out.T


def _init_genrand(s: np.ndarray) -> np.ndarray:
    mt = np.empty((624, len(s)), np.uint64)
    mt[0] = s.astype(np.uint64) & np.uint64(M32)
    for i in range(1, 624):
        p = mt[i - 1]
        mt[i] = (np.uint64(1812433253) * (p ^ (p >> np.uint64(30))) + np.uint64(i)) & np.uint64(M32)
    return mt


def py2(t: np.ndarray, *, n: int) -> np.ndarray:
    """Return Python 2's random() per seed: init_by_array([t]) and two tempered outputs per 53-bit float."""
    base = _init_genrand(np.array([19650218]))[:, 0]
    mt = np.repeat(base[:, None], len(t), axis=1)
    key = t.astype(np.uint64) & np.uint64(M32)
    i = 1
    for _ in range(624):
        p = mt[i - 1]
        mt[i] = ((mt[i] ^ ((p ^ (p >> np.uint64(30))) * np.uint64(1664525))) + key) & np.uint64(M32)
        i += 1
        if i >= 624:
            mt[0] = mt[623]
            i = 1
    for _ in range(623):
        p = mt[i - 1]
        mt[i] = ((mt[i] ^ ((p ^ (p >> np.uint64(30))) * np.uint64(1566083941))) - np.uint64(i)) & np.uint64(M32)
        i += 1
        if i >= 624:
            mt[0] = mt[623]
            i = 1
    mt[0] = np.uint64(0x80000000)
    g = _genrand(mt=mt, n=2 * n, php=False)
    a, b = g[:, 0::2] >> np.uint64(5), g[:, 1::2] >> np.uint64(6)
    return (a.astype(np.float64) * 67108864.0 + b.astype(np.float64)) / 9007199254740992.0


def php_mt(t: np.ndarray, *, n: int) -> np.ndarray:
    """Return PHP 5.3's mt_rand() per seed: init_genrand, the loBit(u) twist, outputs shifted right by one."""
    return (_genrand(mt=_init_genrand(t), n=n, php=True) >> np.uint64(1)).astype(np.int64)


def streams(t: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Return the six key streams per seed, as (seeds, n) runes."""
    g, m = glibc(t, n), php_mt(t, n=n)
    return {
        STREAMS[0]: (drand48(t, n=n) * 29).astype(np.int64),
        STREAMS[1]: g % 29,
        STREAMS[2]: (29.0 * (g / 2147483648.0)).astype(np.int64),
        STREAMS[3]: (py2(t, n=n) * 29).astype(np.int64),
        STREAMS[4]: (29.0 * (m / 2147483648.0)).astype(np.int64),
        STREAMS[5]: m % 29,
    }


def scalar(seed: int, *, n: int) -> dict[str, list[int]]:
    """Return the six streams from #006.2's and #006.2b's scalar generators."""
    g, m = e2b.glibc_rand(seed=seed, n=n), e2b.php_mt(seed=seed, n=n)
    return {
        STREAMS[0]: [int(r * 29) for r in e2.drand48(seed=seed, n=n)],
        STREAMS[1]: [v % 29 for v in g],
        STREAMS[2]: [e2b.php_range(v) for v in g],
        STREAMS[3]: [int(r * 29) for r in e2.py2_random(seed=seed, n=n)],
        STREAMS[4]: [e2b.php_range(v) for v in m],
        STREAMS[5]: [v % 29 for v in m],
    }


def verify() -> list[str]:
    """Return the generators whose vectorised streams match the scalar reference on CHECK seeds."""
    rng = np.random.default_rng(1)
    t = rng.integers(START, END + 1, CHECK)
    vec = streams(t, n=40)
    ok = []
    for name in STREAMS:
        match = sum(list(vec[name][j]) == scalar(int(s), n=40)[name] for j, s in enumerate(t))
        print(f"   {name}: {match} of {CHECK} seeds match the scalar reference on 40 draws")
        if match == CHECK:
            ok.append(name)
    return ok


def prefilter(c: np.ndarray, ks: np.ndarray, sign: int) -> np.ndarray:
    """Score every key's first PRE runes against a head at one sign."""
    return d2.MODEL.score_batch((c[None, :PRE] - sign * ks[:, :PRE]) % lp.N)


def _batch(lo: int) -> dict:
    t = np.arange(lo, min(lo + BATCH, END + 1), dtype=np.int64)
    out = {}
    for name, ks in streams(t, n=PRE).items():
        for h, (_, c, cn) in enumerate(d2.CIPHERS):
            for sign in (1, -1):
                for kind, cc in (("real", np.array(c)), ("null", np.array(cn))):
                    sc = prefilter(cc, ks, sign)
                    top = np.argsort(-sc)[:TOP]
                    out[(name, h, sign, kind)] = (sc[top], t[top])
    return out


def full_key(name: str, *, seed: int) -> list[int]:
    """Return the named generator's full-length key for a seed."""
    return scalar(seed=seed, n=2 * d2.HEAD + 64)[name]


def _beam(item: tuple) -> tuple:
    name, h, sign, kind, seed, pre = item
    _, c, cn = d2.CIPHERS[h]
    sc, p = bs.decrypt(c if kind == "real" else cn, k=full_key(name, seed=seed), off=0, sign=sign, model=d2.MODEL)
    return (sc, name, d2.CIPHERS[h][0], sign, kind, seed, pre, lp.latin(p[:30]))


def controls(cut: dict, rng) -> None:
    """Plant skipping controls under random time seeds and report how many clear the cut."""
    plain = [r for w in lp.plain_segments()[3] for r in w][: d2.HEAD]
    m = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
    found, line = 0, 0
    for j in range(CONTROLS):
        name, seed, sign = STREAMS[j % len(STREAMS)], int(rng.integers(START, END + 1)), 1
        k = full_key(name, seed=seed)
        draw = random.Random(j)
        c = []
        jj = 0
        for pr in plain:
            x = (pr + sign * k[jj]) % lp.N
            jj += 1
            if c and x == c[-1] and draw.random() < 0.81:
                x = (pr + sign * k[jj]) % lp.N
                jj += 1
            c.append(x)
        pre = float(m.score_batch(((np.array(c[:PRE]) - sign * np.array(k[:PRE])) % lp.N)[None, :])[0])
        ranks = pre >= max(cut[(name, h, sign, "real")] for h in range(len(d2.CIPHERS)))
        sc, _ = bs.decrypt(c, k=k, off=0, sign=sign, model=m)
        line += sc >= d2.HIT
        found += bool(ranks) and sc >= d2.HIT
    print(f"#074.1 controls {CONTROLS}: beam reaches the line {line}; found through the prefilter and beam {found}")
    print(f"   found share {found / CONTROLS:.2f}")


def main() -> None:
    """Verify, prefilter every Unix-second seed, then decrypt the best and report."""
    print(f"python {sys.version.split()[0]}; seeds {END - START + 1} ({START} to {END}); heads {len(d2.CIPHERS)}")
    ok = verify()
    if len(ok) < len(STREAMS):
        print(f"   not run: {[s for s in STREAMS if s not in ok]}")
    best: dict = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for part in pool.map(_batch, range(START, END + 1, BATCH)):
            for key, (sc, t) in part.items():
                if key[0] not in ok:
                    continue
                s0, t0 = best.get(key, (np.array([]), np.array([], np.int64)))
                s1, t1 = np.r_[s0, sc], np.r_[t0, t]
                top = np.argsort(-s1)[:TOP]
                best[key] = (s1[top], t1[top])
    cut = {k: float(v[0].min()) for k, v in best.items()}
    items = [(*k, int(t), float(s)) for k, (ss, ts) in best.items() for s, t in zip(ss, ts, strict=True)]
    print(f"#074.1 prefilter done; beam decryptions {len(items)}")
    sys.stdout.flush()
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(_beam, items, chunksize=64))
    real = [r for r in rows if r[4] == "real"]
    null = [r for r in rows if r[4] == "null"]
    rmax, nmax = max(r[0] for r in real), max(r[0] for r in null)
    print(f"#074.1 real max {rmax:.3f}, null max {nmax:.3f}; real hits {sum(r[0] >= d2.HIT for r in real)}")
    print(f"   null hits {sum(r[0] >= d2.HIT for r in null)}; trials clause {rmax > nmax}")
    for r in sorted(real, key=lambda r: -r[0])[:5]:
        print(f"   {r[0]:.3f} {r[1]} | segment {r[2]} sign {r[3]:+d} seed {r[5]} (prefilter {r[6]:.3f}) :: {r[7]}")
    controls(cut=cut, rng=np.random.default_rng(3301))


if __name__ == "__main__":
    main()
