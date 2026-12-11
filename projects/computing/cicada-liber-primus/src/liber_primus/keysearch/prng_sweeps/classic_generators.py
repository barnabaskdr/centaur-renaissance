"""Round #594: Go 1.2 math/rand Intn(29), Marsaglia's 1999 KISS, xorshift32 and SHR3, xorshift64, Borland C rand(),
Delphi Random(29) and GSL 2.8's non-MT generators, each checked against a reference; in-book seeds through #004.2's
skip beam, 32-bit ones and Go through #212's sweep. Stages: control, seeds, sweep (SWEEP_PART i/n).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.classic_generators
"""

import ctypes
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import doublet_avoidance as avoid
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.prng_sweeps import seed_sweep_cost as r211
from liber_primus.keysearch.prng_sweeps import seed_sweep_drand_glibc as r212
from liber_primus.keysearch.shared_engines import go_rng_cooked_table as go_rngcooked
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

U32, U64, NKEY, GO_CHUNK = 0xFFFFFFFF, (1 << 64) - 1, 4 * (d2.HEAD + d2.OFFSETS) + 64, 1 << 14
GO_A, GO_M, GO_Q, GO_R, GO_LEN, GO_TAP, GO_MASK = 48271, (1 << 31) - 1, 44488, 3399, 607, 273, (1 << 63) - 1
GO_MAX31 = (1 << 31) - 1 - (1 << 31) % 29  # Int31n(29) redraws above this
GO_COOKED = np.array(go_rngcooked.COOKED, dtype=np.int64)
KISS0 = (362436069, 521288629, 123456789, 380116160)  # z, w, jsr, jcong as the 1999 post declares them
XS64_SEED = 88172645463325252
GSL = ctypes.CDLL("/opt/homebrew/lib/libgsl.dylib")
GSL.gsl_rng_alloc.restype, GSL.gsl_rng_alloc.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
GSL.gsl_rng_set.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
GSL.gsl_rng_get.restype, GSL.gsl_rng_get.argtypes = ctypes.c_ulong, [ctypes.c_void_p]
GSL.gsl_rng_uniform_int.restype = ctypes.c_ulong
GSL.gsl_rng_uniform_int.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
GSL.gsl_rng_free.argtypes = [ctypes.c_void_p]
GSL.gsl_rng_min.restype = GSL.gsl_rng_max.restype = ctypes.c_ulong
GSL.gsl_rng_min.argtypes = GSL.gsl_rng_max.argtypes = [ctypes.c_void_p]
REDRAWS = 1000  # a seed outside a generator's domain (minstd above its modulus) leaves its range for good
# GSL's rng/test.c: seed (0 keeps the default), steps, the last gsl_rng_get; gfsr4 has none there
GSL_TESTS: dict[str, tuple[int, int, int] | None] = {
    "rand": (1, 10000, 1910041713), "randu": (1, 10000, 1623524161), "cmrg": (1, 10000, 719452880),
    "minstd": (1, 10000, 1043618065), "mrg": (1, 10000, 2064828650), "taus": (1, 10000, 2733957125),
    "taus2": (1, 10000, 2733957125), "taus113": (1, 1000, 1925420673), "transputer": (1, 10000, 1244127297),
    "vax": (1, 10000, 3051034865), "borosh13": (1, 10000, 2513433025), "fishman18": (1, 10000, 330402013),
    "fishman2x": (1, 10000, 540133597), "knuthran2": (1, 10000, 1084477620),
    "knuthran": (310952, 1009 * 2009 + 1, 461390032), "knuthran2002": (310952, 1, 708622036),
    "lecuyer21": (1, 10000, 2006618587), "waterman14": (1, 10000, 3776680385), "coveyou": (6, 10000, 1416754246),
    "fishman20": (6, 10000, 248127575), "ranlux": (314159265, 10000, 12077992),
    "ranlux389": (314159265, 10000, 165942), "ranlxs0": (1, 10000, 11904320), "ranlxs1": (1, 10000, 8734328),
    "ranlxs2": (1, 10000, 6843140), "ranlxd1": (1, 10000, 1998227290), "ranlxd2": (1, 10000, 3949287736),
    "slatec": (1, 10000, 45776), "uni": (1, 10000, 9214), "uni32": (1, 10000, 1155229825), "zuf": (1, 10000, 3970),
    "r250": (1, 10000, 1100653588), "tt800": (0, 10000, 2856609219), "ran0": (0, 10000, 1115320064),
    "ran1": (0, 10000, 1491066076), "ran2": (0, 10000, 1701364455), "ran3": (0, 10000, 186340785),
    "ranmar": (1, 10000, 14428370), "rand48": (0, 10000, 0xDE095043), "random8_glibc2": (0, 10000, 1910041713),
    "random32_glibc2": (0, 10000, 1587395585), "random64_glibc2": (0, 10000, 52848624),
    "random128_glibc2": (0, 10000, 1908609430), "random256_glibc2": (0, 10000, 179943260),
    "random8_bsd": (0, 10000, 1910041713), "random32_bsd": (0, 10000, 1663114331),
    "random64_bsd": (0, 10000, 864469165), "random128_bsd": (0, 10000, 1457025928),
    "random256_bsd": (0, 10000, 1216357476), "random8_libc5": (0, 10000, 1910041713),
    "random32_libc5": (0, 10000, 1967452027), "random64_libc5": (0, 10000, 2106639801),
    "random128_libc5": (0, 10000, 428084942), "random256_libc5": (0, 10000, 116367984),
    "ranf": (0, 10000, 2152890433), "gfsr4": None,
}  # fmt: skip


def _seedrand(x: np.ndarray) -> np.ndarray:
    x = GO_A * (x % GO_Q) - GO_R * (x // GO_Q)
    return np.where(x < 0, x + GO_M, x)


def _go_vec(seeds: np.ndarray) -> np.ndarray:
    s = seeds.astype(np.int64) % GO_M
    x = np.where(s == 0, 89482311, s)
    vec = np.empty((len(s), GO_LEN), dtype=np.int64)
    for i in range(-20, GO_LEN):
        x = _seedrand(x)
        if i >= 0:
            u = x << 40  # wraps like Go's int64 shift
            x = _seedrand(x)
            u ^= x << 20
            x = _seedrand(x)
            vec[:, i] = (u ^ x ^ GO_COOKED[i]) & GO_MASK
    return vec


def _go_int63(vec: np.ndarray, *, m: int) -> np.ndarray:
    tap, feed, out = 0, GO_LEN - GO_TAP, np.empty((len(vec), m), dtype=np.int64)
    for j in range(m):
        tap, feed = (tap - 1) % GO_LEN, (feed - 1) % GO_LEN
        with np.errstate(over="ignore"):
            vec[:, feed] = (vec[:, feed] + vec[:, tap]) & GO_MASK
        out[:, j] = vec[:, feed]
    return out


def _go_chunk(seeds: np.ndarray, *, n: int) -> np.ndarray:
    draws = _go_int63(_go_vec(seeds), m=n + 4) >> 32
    out = draws[:, :n] % 29
    for r in np.flatnonzero((draws[:, : n + 1] > GO_MAX31).any(axis=1)):
        kept = draws[r][draws[r] <= GO_MAX31]
        if len(kept) < n:
            raise ValueError(f"Go seed {seeds[r]}: more redraws than the margin")
        out[r] = kept[:n] % 29
    return out


def go(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return Go 1.2's rand.New(rand.NewSource(seed)).Intn(29), n values per seed."""
    return np.concatenate([_go_chunk(seeds[a : a + GO_CHUNK], n=n) for a in range(0, len(seeds), GO_CHUNK)])


def _xorshift(a: int, *, b: int, c: int) -> Callable[[np.ndarray, int], np.ndarray]:
    def f(states: np.ndarray, n: int) -> np.ndarray:
        y, out = states.astype(np.uint64) & np.uint64(U32), np.empty((len(states), n), dtype=np.int64)
        for j in range(n):
            y ^= (y << np.uint64(a)) & np.uint64(U32)
            y ^= y >> np.uint64(b)
            y ^= (y << np.uint64(c)) & np.uint64(U32)
            out[:, j] = (y % np.uint64(29)).astype(np.int64)
        return out

    return f


def borland(states: np.ndarray, n: int) -> np.ndarray:
    """Return Borland C rand() % 29 from each 32-bit state, n values per state."""
    x, out = states.astype(np.uint64) & np.uint64(U32), np.empty((len(states), n), dtype=np.int64)
    for j in range(n):
        x = (x * np.uint64(22695477) + np.uint64(1)) & np.uint64(U32)
        out[:, j] = ((x >> np.uint64(16)) & np.uint64(0x7FFF)).astype(np.int64) % 29
    return out


def delphi(states: np.ndarray, n: int) -> np.ndarray:
    """Return Delphi Random(29), the top 32 bits of RandSeed * 29, from each 32-bit RandSeed, n values per state."""
    x, out = states.astype(np.uint64) & np.uint64(U32), np.empty((len(states), n), dtype=np.int64)
    for j in range(n):
        x = (x * np.uint64(134775813) + np.uint64(1)) & np.uint64(U32)
        out[:, j] = ((x * np.uint64(29)) >> np.uint64(32)).astype(np.int64)
    return out


# name: (keys from seeds or states, the space the sweep covers)
SWEPT: dict[str, tuple[Callable[[np.ndarray, int], np.ndarray], int]] = {
    "xorshift32 [13,17,5] % 29": (_xorshift(13, b=17, c=5), 1 << 32),
    "SHR3 [17,13,5] % 29": (_xorshift(17, b=13, c=5), 1 << 32),
    "Borland C rand() % 29": (borland, 1 << 31),  # bits 30..16 read only the state mod 2^31
    "Delphi Random(29)": (delphi, 1 << 32),
    "Go 1.2 Intn(29)": (go, 1 << 31),
}
r211.GENERATORS.clear()
r211.GENERATORS.update({name: fn for name, (fn, _) in SWEPT.items()})


def kiss(state: tuple[int, int, int, int], *, n: int) -> tuple[list[int], tuple[int, int, int, int]]:
    """Return n raw 32-bit KISS outputs from (z, w, jsr, jcong) as the 1999 post's #defines, and the state after."""
    z, w, jsr, jcong = state
    out = []
    for _ in range(n):
        z = (36969 * (z & 65535) + (z >> 16)) & U32
        w = (18000 * (w & 65535) + (w >> 16)) & U32
        jcong = (69069 * jcong + 1234567) & U32
        jsr ^= (jsr << 17) & U32
        jsr ^= jsr >> 13
        jsr ^= (jsr << 5) & U32
        out.append(((((z << 16) + w) & U32) ^ jcong) + jsr & U32)
    return out, (z, w, jsr, jcong)


def xorshift64(seed: int, *, n: int) -> list[int]:
    """Return n successive xorshift64 states for a seed."""
    x, out = seed & U64, []
    for _ in range(n):
        x ^= (x << 13) & U64
        x ^= x >> 7
        x ^= (x << 17) & U64
        out.append(x)
    return out


def gsl_keys(name: str, *, seed: int, n: int, lib: bool = False) -> list[int] | None:
    """Return n values of gsl_rng_uniform_int(r, 29) after gsl_rng_set, or None past REDRAWS redraws in a row."""
    r = GSL.gsl_rng_alloc(ctypes.c_void_p.in_dll(GSL, f"gsl_rng_{name}").value)
    GSL.gsl_rng_set(r, seed & U64)
    lo = GSL.gsl_rng_min(r)
    scale, out = (GSL.gsl_rng_max(r) - lo) // 29, []
    while len(out) < n:
        if lib:
            out.append(GSL.gsl_rng_uniform_int(r, 29))
            continue
        for _ in range(REDRAWS):
            k = ((GSL.gsl_rng_get(r) - lo) & U64) // scale
            if k < 29:
                out.append(k)
                break
        else:
            GSL.gsl_rng_free(r)
            return None
    GSL.gsl_rng_free(r)
    return out


def _gsl_check(name: str) -> bool | None:
    test = GSL_TESTS[name]
    if test is None:
        return None
    seed, n, want = test
    r = GSL.gsl_rng_alloc(ctypes.c_void_p.in_dll(GSL, f"gsl_rng_{name}").value)
    if seed:
        GSL.gsl_rng_set(r, seed)
    k = 0
    for _ in range(n):
        k = GSL.gsl_rng_get(r)
    GSL.gsl_rng_free(r)
    return k == want


def verify() -> dict[str, bool]:
    """Return each reference check: Go's regress_test golden values, the 1999 post's test lines and GSL's test.c."""
    int63 = _go_int63(_go_vec(np.array([0])), m=3)[0].tolist()  # regress_test.go reseeds 0 before each method
    raw, ints = iter(_go_int63(_go_vec(np.array([0])), m=12)[0] >> 32), []
    for n in (1, 10, 32, 1 << 20):
        v = next(raw)
        while v > (1 << 31) - 1 - (1 << 31) % n:
            v = next(raw)
        ints.append(int(v % n))
    ks, (_, _, jsr, cong) = kiss((12345, 65435, 34221, 12345), n=256 + 10**6)
    for _ in range(10**6):
        cong = (69069 * cong + 1234567) & U32
    shr = int(_xorshift(17, b=13, c=5)(np.array([jsr]), 10**6)[0, -1])
    for _ in range(10**6):
        jsr ^= (jsr << 17) & U32
        jsr ^= jsr >> 13
        jsr ^= (jsr << 5) & U32
    gsl = {name: _gsl_check(name) for name in GSL_TESTS}
    same = all(
        gsl_keys(name=g, seed=s, n=200) == gsl_keys(name=g, seed=s, n=200, lib=True)
        for g in GSL_TESTS
        for s in (1, 3301)
    )
    return {
        "Go Int63 after Seed(0), first 3 (regress_test.go)": int63
        == [8717895732742165505, 2259404117704393152, 6050128673802995827],
        "Go Int31n(1, 10, 32, 2^20) after Seed(0) (regress_test.go)": ints == [0, 4, 25, 310570],
        "KISS millionth after settable (1999 post)": ks[-1] == 1372460312,
        "CONG millionth after KISS (1999 post)": cong == 1529210297,
        "SHR3 millionth after CONG (1999 post), and the vector form": jsr == 2642725982 and shr == jsr % 29,
        f"GSL test.c, {sum(v is not None for v in gsl.values())} generators": all(
            v for v in gsl.values() if v is not None
        ),
        "GSL uniform_int in Python equals the library's at seeds 1 and 3301": same,
    }


def go_seed(seed: int) -> int:
    """Return Go's Seed reduction of an int64: seed % (2^31 - 1), made non-negative, with 0 standing for itself."""
    s = ((seed & U64) ^ (1 << 63)) - (1 << 63)
    r = abs(s) % GO_M * (1 if s >= 0 else -1)
    return r + GO_M if r < 0 else r


def keys(seed: int | None) -> list[tuple[str, list[int]]]:
    """Return every in-book key at one seed, or the generators' declared default states for None."""
    out = []
    if seed is None:
        states, xs = [("default", KISS0)], [("default", XS64_SEED)]
    else:
        s32 = seed & U32
        states = []
        for i, v in enumerate("zwJC"):
            st = list(KISS0)
            st[i] = s32
            states.append((f"{v} = seed", (st[0], st[1], st[2], st[3])))
        states += [("all = seed", (s32, s32, s32, s32))]
        xs = [("seed", seed & U64)] if seed & U64 else []
        one = np.array([s32])
        out += [(f"{name} {s32}", list(fn(one, NKEY)[0])) for name, (fn, _) in SWEPT.items() if "Go" not in name]
        out.append((f"Go 1.2 Intn(29) {seed}", list(go(np.array([go_seed(seed)]), NKEY)[0])))
        gk = {g: gsl_keys(name=g, seed=s32, n=NKEY) for g in GSL_TESTS}  # ran1 segfaults on seeds above 2^32
        out += [(f"GSL {g} {s32}", k) for g, k in gk.items() if k is not None]
    for label, st in states:
        raw, _ = kiss(st, n=NKEY)
        out += [(f"KISS {label} % 29", [v % 29 for v in raw])]
        out += [(f"KISS {label} UNI", [int(v * 2.328306e-10 * 29) for v in raw])]
    for label, x in xs:
        raw = xorshift64(x, n=NKEY)
        out += [
            (f"xorshift64 {label} % 29", [v % 29 for v in raw]),
            (f"xorshift64 {label} 29x", [v * 29 >> 64 for v in raw]),
        ]
    return out


def seed_work(seed: int | None) -> list[tuple]:
    """Search every key form for a seed against each segment and its permuted copy."""
    out = []
    for name, k in keys(seed):
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, name, i, desc))
    return out


def _control(item: tuple[str, list[int], int]) -> float:
    _name, k, off = item
    avoid.RNG.seed(off)  # the skip draws otherwise depend on which plants this worker ran before
    c = k1.encipher(plain=r212.PLAIN[3][: d2.HEAD], k=np.array(k), off=off)
    return d2.best_over(c, k=k, model=r212.HELD)[0]


def _rank(item: tuple[str, int, int]) -> tuple[str, int]:
    name, seed, sample = item
    fn, space = SWEPT[name]
    avoid.RNG.seed(seed)  # as in _control
    c = r212.plant(name=name, seed=seed)[: r211.PRE]
    own = r211.prefilter(c=c, k=fn(np.array([seed]), r211.PRE), model=r212.HELD)[0]
    rng, above = np.random.default_rng(seed), 0
    for _ in range(sample // r211.BATCH):
        k = fn(rng.integers(0, space, r211.BATCH, dtype=np.int64), r211.PRE)
        above += int((r211.prefilter(c=c, k=k, model=r212.HELD) > own).sum())
    return name, above


def seeds() -> list[int | None]:
    """Return the default-seed marker followed by the sorted in-book seeds."""
    return [None, *sorted({1, *e2.seeds()})]


def main() -> None:
    """Verify the references, then run the STAGE (control, seeds or sweep)."""
    stage, t = os.environ["STAGE"], time.time()
    ok = verify()
    print(f"references: {ok}", flush=True)
    if not all(ok.values()):
        return
    parts = int(os.environ.get("PARTS", "64"))
    if stage == "control":
        rng = np.random.default_rng(594)
        book = [s for s in seeds() if s is not None]
        pool_keys = [keys(book[int(j)]) for j in rng.choice(len(book), 10, replace=False)]
        picks = [ks[int(rng.integers(len(ks)))] for ks in pool_keys]
        items = [(n, k, int(rng.integers(0, d2.OFFSETS))) for n, k in picks]
        sample = 1 << 20
        ranks = [(n, int(rng.integers(0, space))) for n, (_, space) in SWEPT.items() for _ in range(10)]
        with ProcessPoolExecutor(max_workers=10) as pool:
            ctrls = list(pool.map(_control, items))
            print(f"controls {[(n[:24], round(c, 3)) for (n, _, _), c in zip(items, ctrls, strict=True)]}")
            print(f"controls found {sum(c >= d2.HIT for c in ctrls)} of 10 ({time.time() - t:.0f} s)", flush=True)
            for name, above in pool.map(_rank, [(n, s, sample) for n, s in ranks]):
                frac = r212.KEEP / (SWEPT[name][1] // parts)
                print(
                    f"  prefilter {name}: {above} of {sample} sample seeds above the plant; kept {above < frac * sample}"
                )
            for name, (fn, _) in SWEPT.items():
                t0 = time.time()
                k = fn(np.arange(r211.BATCH, dtype=np.int64), r211.PRE)
                t1 = time.time()
                for _, c, _ in d2.CIPHERS:
                    r211.prefilter(c=np.array(c[: r211.PRE]), k=k, model=d2.MODEL)
                print(f"  batch {name}: keys {t1 - t0:.2f} s, prefilter x8 {time.time() - t1:.2f} s", flush=True)
        print(f"seeds {len(seeds())}; keys at one seed {len(keys(3301))}; finished in {time.time() - t:.0f} s")
        return
    rules_clean("594")
    if stage == "seeds":
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows = [r for rs in pool.map(seed_work, seeds()) for r in rs]
        real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        print(f"seeds {len(seeds())}; decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}")
        print(f"real hits {int((real >= d2.HIT).sum())}, null hits {int((null >= d2.HIT).sum())}")
        for r in sorted(rows, key=lambda r: -r[0])[:5]:
            print(f"  {r[0]:.3f} seg {r[3]} {r[2]} {r[4]}", flush=True)
        print(f"finished in {time.time() - t:.0f} s")
    elif stage == "sweep":
        r211.verify = lambda: ok  # ty: ignore[invalid-assignment]  # this round's references, checked above
        for name, (fn, space) in SWEPT.items():
            r211.GENERATORS.clear()
            r211.GENERATORS[name] = fn  # the workers keep the full dict
            r212.SPAN = space // parts  # ty: ignore[invalid-assignment]  # ty reads the constant as a Literal
            r212.main()


if __name__ == "__main__":
    main()
