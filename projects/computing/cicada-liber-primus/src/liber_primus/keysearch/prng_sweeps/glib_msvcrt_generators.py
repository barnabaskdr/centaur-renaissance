"""Round #584: runtime generators. GLib GRand (versions 2.0 and 2.2), MSVCRT rand() % 29, VB Rnd, V8 2014's MWC1616
Math.random and macOS rand() % 29, each checked against a reference; in-book seeds through #004.2's skip beam, and
every seed or state through #212's sweep. Stages: control, seeds, sweep (SWEEP_PART i/n).
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.glib_msvcrt_generators
"""

import ctypes
import ctypes.util
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.prng_sweeps import seed_sweep_cost as r211
from liber_primus.keysearch.prng_sweeps import seed_sweep_drand_glibc as r212
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

U32, NKEY = 0xFFFFFFFF, 4 * (d2.HEAD + d2.OFFSETS) + 64
MT_N, MT_M, MT_A = 624, 397, 0x9908B0DF
G_T = 2.3283064365386962890625e-10
# GLib 2.2's g_rand_int_range(0, 29) redraws above this: 2^32 - 1 - (2^32 mod 29)
G_MAX = U32 - ((0x80000000 % 29) * 2 - 29 if (0x80000000 % 29) * 2 >= 29 else (0x80000000 % 29) * 2)


def msvcrt(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return MSVCRT rand() % 29 after srand(seed), n values per seed."""
    x, out = seeds.astype(np.uint64) & np.uint64(U32), np.empty((len(seeds), n), dtype=np.int64)
    for j in range(n):
        x = (x * np.uint64(214013) + np.uint64(2531011)) & np.uint64(U32)
        out[:, j] = ((x >> np.uint64(16)) & np.uint64(0x7FFF)).astype(np.int64) % lp.N
    return out


def vb(states: np.ndarray, n: int) -> np.ndarray:
    """Return VB6 Int(29 * Rnd) in single precision from each 24-bit state, n values per state."""
    x, out = states.astype(np.int64) & 0xFFFFFF, np.empty((len(states), n), dtype=np.int64)
    for j in range(n):
        x = (x * 1140671485 + 12820163) & 0xFFFFFF
        out[:, j] = np.floor(np.float32(29) * (x.astype(np.float32) / np.float32(1 << 24))).astype(np.int64)
    return out


def v8(states: np.ndarray, n: int) -> np.ndarray:
    """Return Math.floor(29 * Math.random()) from V8 3.28's r0 half; r1 only fills x's low 16 bits."""
    r0, out = states.astype(np.int64) & U32, np.empty((len(states), n), dtype=np.int64)
    for j in range(n):
        r0 = (18273 * (r0 & 0xFFFF) + (r0 >> 16)) & U32
        out[:, j] = (29 * (r0 & 0xFFFF)) >> 16
    return out


def macos(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return macOS libc rand() % 29 after srand(seed), n values per seed."""
    x, out = seeds.astype(np.int64) & U32, np.empty((len(seeds), n), dtype=np.int64)
    for j in range(n):
        x = np.where(x == 0, 123459876, x)
        x = 16807 * (x % 127773) - 2836 * (x // 127773)
        x = np.where(x < 0, x + 0x7FFFFFFF, x)
        out[:, j] = (x % (1 << 31)) % lp.N
    return out


def mt_raw(seeds: np.ndarray, *, n: int, version: int) -> np.ndarray:
    """Return GLib g_rand_int's first n outputs after g_rand_set_seed under G_RANDOM_VERSION 2.0 or 2.2."""
    m = seeds.astype(np.uint64) & np.uint64(U32)
    if version == 20:
        m = np.where(m == 0, np.uint64(0x6B842128), m)
    # x[624 + k] = x[k + 397] ^ twist(x[k], x[k + 1]), and output k tempers x[624 + k]; keep only the words read
    keep = set(range(n + 1)) | set(range(MT_M, MT_M + n))
    x = {0: m}
    for i in range(1, MT_N):
        if version == 20:
            m = (np.uint64(69069) * m) & np.uint64(U32)
        else:
            m = (np.uint64(1812433253) * (m ^ (m >> np.uint64(30))) + np.uint64(i)) & np.uint64(U32)
        if i in keep:
            x[i] = m
    out = np.empty((len(seeds), n), dtype=np.uint64)
    for k in range(n):
        y = (x[k] & np.uint64(0x80000000)) | (x[k + 1] & np.uint64(0x7FFFFFFF))
        x[MT_N + k] = x[k + MT_M] ^ (y >> np.uint64(1)) ^ np.where(y & np.uint64(1), np.uint64(MT_A), np.uint64(0))
        y = x[MT_N + k]
        y = y ^ (y >> np.uint64(11))
        y = y ^ ((y << np.uint64(7)) & np.uint64(0x9D2C5680))
        y = y ^ ((y << np.uint64(15)) & np.uint64(0xEFC60000))
        y = y ^ (y >> np.uint64(18))
        out[:, k] = y & np.uint64(U32)
    return out


def glib20(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return g_rand_int_range(0, 29) under GLib 2.0's seeding and double mapping."""
    y = mt_raw(seeds, n=n, version=20).astype(np.float64)
    return (y * (G_T + G_T * G_T) * 29).astype(np.int64)


def glib22(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return g_rand_int_range(0, 29) under GLib 2.2's seeding and redraw-then-modulo mapping."""
    y = mt_raw(seeds, n=n + 4, version=22)
    ok = y <= np.uint64(G_MAX)
    out = (y[:, :n] % np.uint64(29)).astype(np.int64)
    for r in np.flatnonzero(~ok[:, : n + 1].all(axis=1)):
        kept = y[r][ok[r]]
        if len(kept) < n:
            raise ValueError(f"seed {seeds[r]}: more redraws than the margin")
        out[r] = (kept[:n] % np.uint64(29)).astype(np.int64)
    return out


# name: (keys from seeds, the seed or state space the sweep covers)
GENS: dict[str, tuple[Callable[[np.ndarray, int], np.ndarray], int]] = {
    "GLib 2.2 g_rand_int_range": (glib22, 1 << 32),
    "GLib 2.0 g_rand_int_range": (glib20, 1 << 32),
    "MSVCRT rand() % 29": (msvcrt, 1 << 32),
    "macOS rand() % 29": (macos, 1 << 32),
    "V8 MWC1616 floor(29 * random)": (v8, 1 << 32),
    "VB6 Int(29 * Rnd)": (vb, 1 << 24),
}


# Spawned workers rebuild this at import, so every generator is there by name; main narrows its own copy per sweep.
r211.GENERATORS.clear()
r211.GENERATORS.update({name: fn for name, (fn, _) in GENS.items()})


def verify() -> dict[str, bool]:
    """Check each port against numpy's legacy MT19937 and the macOS libc on eight seeds."""
    seeds = np.array([0, 1, 3301, 1033, 761, 2**31 - 1, 2**31, U32])
    bg = np.random.MT19937()
    ref22 = []
    for s in seeds:
        bg._legacy_seeding(int(s))
        ref22.append(bg.random_raw(NKEY))
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    refmac = []
    for s in seeds:
        libc.srand(ctypes.c_uint(int(s)))
        refmac.append([libc.rand() % 29 for _ in range(30)])
    return {
        "MT19937 init_genrand (numpy's legacy seeding)": bool(
            (mt_raw(seeds, n=NKEY, version=22) == np.array(ref22)).all()
        ),
        "macOS rand (this Mac's libc)": bool((macos(seeds, 30) == np.array(refmac)).all()),
        "VB Rnd first value 0.7055475 (KB 231847)": abs(
            ((327680 * 1140671485 + 12820163) % (1 << 24)) / (1 << 24) - 0.7055475
        )
        < 1e-7,
        "MSVCRT srand(1) gives 41, 18467, 6334, 26500, 19169": msvcrt(np.array([1]), 5)[0].tolist()
        == [v % 29 for v in (41, 18467, 6334, 26500, 19169)],
    }


def seed_work(seed: int) -> list[tuple]:
    """Search every key form for a seed against each segment and its permuted copy."""
    out = []
    for name, (fn, _) in GENS.items():
        if name.startswith("VB"):
            continue
        k = list(fn(np.array([seed]), NKEY)[0])
        for i, c, cn in d2.CIPHERS:
            sc, desc = d2.best_over(c, k=k, model=d2.MODEL)
            scn, _ = d2.best_over(cn, k=k, model=d2.MODEL)
            out.append((sc, scn, seed, name, i, desc))
    return out


def main() -> None:
    """Verify the references, then run the STAGE (control, seeds or sweep)."""
    stage = os.environ["STAGE"]
    ok = verify()
    print(f"references: {ok}", flush=True)
    if not all(ok.values()):
        return
    if stage == "control":
        held = lp.NGram([s for n, s in enumerate(d2.plain) if n != 3])
        for name, (fn, _) in GENS.items():
            k = list(fn(np.array([3301]), NKEY)[0])
            c = k1.encipher(plain=d2.plain[3][: d2.HEAD], k=np.array(k), off=5)
            sc, desc = d2.best_over(c, k=k, model=held)
            print(f"control {name} seed 3301 at offset 5: {sc:.3f} ({desc[:22]}); hit {sc >= d2.HIT}", flush=True)
        return
    rules_clean("584")
    if stage == "seeds":
        seeds = sorted({s & U32 for s in {1, *e2.seeds()}})
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows = [r for rs in pool.map(seed_work, seeds) for r in rs]
        real, null = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        print(f"seeds {len(seeds)}; decodes {len(rows)}; real max {real.max():.3f}, null max {null.max():.3f}")
        for r in sorted(rows, key=lambda r: -r[0])[:5]:
            print(f"  {r[0]:.3f} seg {r[4]} seed {r[2]} {r[3]} {r[5]}", flush=True)
    elif stage == "sweep":
        _, parts = map(int, os.environ["SWEEP_PART"].split("/"))
        r211.verify = lambda: ok  # ty: ignore[invalid-assignment]  # this round's references, checked above
        for name, (fn, space) in GENS.items():
            r211.GENERATORS.clear()
            r211.GENERATORS[name] = fn  # the workers keep the full dict
            r212.SPAN = space // parts  # ty: ignore[invalid-assignment]  # ty reads the constant as a Literal
            r212.main()


if __name__ == "__main__":
    main()
