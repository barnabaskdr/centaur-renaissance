"""Round #211: the cost of a 32-bit seed sweep. Perl's drand48 int(rand(29)) and glibc 2.15 rand() % 29, vectorised
over seeds and checked against the per-seed references, feed a 30-rune no-skip prefilter on each unsolved segment;
seeds per second on 12 processes and the top-1,000 recall of skip-rule plants decide what runs next.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.seed_sweep_cost
"""

import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.prng_era_generators import ubuntu_libc_generators as e2b
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

PRE, BATCH, TIMED, TOPN, PLANTS, M48 = 30, 1 << 16, 1 << 20, 1000, 10, (1 << 48) - 1
# 2012-01-01 to 2014-12-31 is 1,096 days
FULL, HOURS, STAMPS = 1 << 32, 8.0, 1096 * 86400


def drand(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return Perl's int(rand(29)) on drand48 for each seed, n values each."""
    x = ((seeds.astype(np.uint64) & np.uint64(0xFFFFFFFF)) << np.uint64(16)) + np.uint64(0x330E)
    out = np.empty((len(seeds), n), dtype=np.int64)
    for j in range(n):
        x = (np.uint64(0x5DEECE66D) * x + np.uint64(0xB)) & np.uint64(M48)
        out[:, j] = ((x * np.uint64(29)) >> np.uint64(48)).astype(np.int64)
    return out


def glibc(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return glibc 2.15 rand() % 29 for each seed, n values each, after the 344-step warm-up."""
    w = seeds.astype(np.int64) & 0xFFFFFFFF
    w = np.where(w == 0, 1, w)
    w = np.where(w >= 1 << 31, w - (1 << 32), w)
    r = np.empty((len(seeds), 344 + n), dtype=np.int64)
    r[:, 0] = w
    for i in range(1, 31):
        q = np.sign(r[:, i - 1]) * (np.abs(r[:, i - 1]) // 127773)
        v = 16807 * (r[:, i - 1] - q * 127773) - 2836 * q
        r[:, i] = np.where(v < 0, v + 2147483647, v)
    r[:, :31] &= 0xFFFFFFFF
    r[:, 31:34] = r[:, 0:3]
    for i in range(34, 344 + n):
        r[:, i] = (r[:, i - 31] + r[:, i - 3]) & 0xFFFFFFFF
    return (r[:, 344:] >> 1) % lp.N


GENERATORS: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "perl int(rand(29))": drand,
    "glibc rand() % 29": glibc,
}


def verify() -> dict[str, bool]:
    """Check each vectorised generator against the per-seed reference on 100 seeds."""
    seeds = np.arange(100) * 104729 + 3301
    ref = {
        "perl int(rand(29))": [[int(r * 29) for r in e2.drand48(seed=int(s), n=PRE)] for s in seeds],
        "glibc rand() % 29": [[v % 29 for v in e2b.glibc_rand(seed=int(s), n=PRE)] for s in seeds],
    }
    return {name: bool((GENERATORS[name](seeds, PRE) == np.array(ref[name])).all()) for name in GENERATORS}


def prefilter(c: np.ndarray, k: np.ndarray, model: lp.NGram) -> np.ndarray:
    """Return each key's better trigram score at the plus and minus signs."""
    return np.maximum(model.score_batch((c[None, :] - k) % lp.N), model.score_batch((c[None, :] + k) % lp.N))


def _timed(item: tuple[str, int]) -> int:
    name, start = item
    k = GENERATORS[name](np.arange(start, start + BATCH, dtype=np.int64), PRE)
    for _, c, _ in d2.CIPHERS:
        prefilter(c=np.array(c[:PRE]), k=k, model=d2.MODEL)
    return BATCH


def main() -> None:
    """Verify, time the vectorised sweep per generator and measure the prefilter's recall of plants."""
    rng = np.random.default_rng(211)
    print(f"python {sys.version.split()[0]}; segments {len(d2.CIPHERS)}; prefilter {PRE} runes", flush=True)
    ok = verify()
    print(f"references on 100 seeds: {ok}", flush=True)
    rates = {}
    with ProcessPoolExecutor(max_workers=12) as pool:
        for name in (n for n, v in ok.items() if v):
            t = time.time()
            done = sum(pool.map(_timed, [(name, s) for s in range(0, TIMED, BATCH)]))
            rates[name] = done / (time.time() - t)
            print(
                f"{name}: {rates[name]:,.0f} seeds/s; 2^32 seeds at offset 0 {FULL / rates[name] / 3600:.1f} h, at "
                f"offsets 0-31 {32 * FULL / rates[name] / 3600:.1f} h; 2012-2014 timestamps "
                f"{STAMPS / rates[name] / 3600:.2f} h",
                flush=True,
            )
    full = sum(FULL / r for r in rates.values()) / 3600
    stamps = sum(STAMPS / r for r in rates.values()) / 3600
    print(f"both generators: full sweep at offset 0 {full:.1f} h; timestamps {stamps:.2f} h; budget {HOURS} h")

    plain = [[r for w in ws for r in w] for ws in lp.plain_segments()]
    m = lp.NGram([s for n, s in enumerate(plain) if n != 3])
    found = 0
    for name in rates:
        for _j in range(PLANTS):
            base = int(rng.integers(FULL - TIMED))
            seed = base + int(rng.integers(TIMED))
            key = GENERATORS[name](np.array([seed]), 120)[0]
            c = np.array(k1.encipher(plain=plain[3][:120], k=key, off=0)[:PRE])
            scores = np.concatenate(
                [
                    prefilter(c=c, k=GENERATORS[name](np.arange(s, s + BATCH, dtype=np.int64), PRE), model=m)
                    for s in range(base, base + TIMED, BATCH)
                ]
            )
            rank = int((scores > scores[seed - base]).sum())
            found += rank < TOPN
            print(f"   plant {name} seed {seed}: rank {rank} of {TIMED}", flush=True)
    print(f"power: {found} of {PLANTS * len(rates)} plants in the top {TOPN}")
    verdict = (
        "no run: needs a skip-aware prefilter"
        if found < PLANTS * len(rates) / 2
        else "full sweep runs on the CPU in parts"
        if full <= HOURS
        else "timestamp seeds run next; the full sweep waits for the GPU"
        if stamps <= HOURS
        else "neither fits the CPU budget; the sweep waits for the GPU"
    )
    print(f"decision: {verdict}")


if __name__ == "__main__":
    main()
