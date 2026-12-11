"""Round #212: every 32-bit seed of #211's Perl drand48 and glibc rand generators, offset 0. SWEEP_PART i/32 takes 2^27
seeds; the 30-rune prefilter keeps each generator's 16,384 best seeds per real, null and plant ciphertext, and those
go to b_skipdec's skip beam; one plant per generator per part measures the cut's power.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.seed_sweep_drand_glibc
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_sweeps import seed_sweep_cost as r211
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

PARTS, KEEP, KLEN, HIT = 32, 16384, 2 * d2.HEAD + 8, k1.HIT
SPAN = r211.FULL // PARTS
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def plant(name: str, seed: int) -> np.ndarray:
    """Return a head enciphered under the named generator's key for the given seed."""
    key = r211.GENERATORS[name](np.array([seed]), KLEN)[0]
    return np.array(k1.encipher(plain=PLAIN[3][: d2.HEAD], k=key, off=0))


def _batch(item: tuple[str, int, list[np.ndarray], list[bool]]) -> list[tuple[np.ndarray, np.ndarray]]:
    name, start, cs, held = item
    seeds = np.arange(start, start + r211.BATCH, dtype=np.int64)
    k = r211.GENERATORS[name](seeds, r211.PRE)
    out = []
    for c, h in zip(cs, held, strict=True):
        sc = r211.prefilter(c=c[: r211.PRE], k=k, model=HELD if h else d2.MODEL)
        top = np.argpartition(-sc, KEEP)[:KEEP]
        out.append((sc[top], seeds[top]))
    return out


def _beam(item: tuple[str, np.ndarray, np.ndarray, bool]) -> tuple[float, int, str]:
    name, c, seeds, held = item
    m = HELD if held else d2.MODEL
    best = (-99.0, -1, "")
    for seed, k in zip(seeds, r211.GENERATORS[name](seeds, KLEN), strict=True):
        for sign in (1, -1):
            sc, p = d2.decrypt(list(c), k=list(k), off=0, sign=sign, model=m)
            if sc > best[0]:
                best = (sc, int(seed), f"sign {sign:+d} :: {lp.latin(p[:30])}")
    return best


def main() -> None:
    """Sweep this part's seeds for every generator and report the best finds per ciphertext."""
    i, n = map(int, os.environ.get("SWEEP_PART", "0/32").split("/"))
    lo, hi = i * SPAN, (i + 1) * SPAN
    rng = np.random.default_rng(212 * 1000 + i)
    t = time.time()
    ok = r211.verify()
    print(f"python {sys.version.split()[0]}; part {i}/{n}: seeds {lo} to {hi - 1}; keep {KEEP}; references {ok}")
    if not all(ok.values()):
        return
    sets = [(f"segment {s} real", c) for s, c, _ in d2.CIPHERS] + [(f"segment {s} null", cn) for s, _, cn in d2.CIPHERS]
    found = 0
    with ProcessPoolExecutor(max_workers=12) as pool:
        for name in r211.GENERATORS:
            ps = int(rng.integers(lo, hi))
            labels = [lb for lb, _ in sets] + ["plant"]
            cs = [np.array(c) for _, c in sets] + [plant(name=name, seed=ps)]
            held = [False] * len(sets) + [True]
            jobs = [(name, s, cs, held) for s in range(lo, hi, r211.BATCH)]
            score = [np.empty(0)] * len(cs)
            kept = [np.empty(0, dtype=np.int64)] * len(cs)
            for res in pool.map(_batch, jobs, chunksize=8):
                for j, (sc, sd) in enumerate(res):
                    score[j], kept[j] = np.concatenate([score[j], sc]), np.concatenate([kept[j], sd])
                    if len(score[j]) > 4 * KEEP:
                        top = np.argpartition(-score[j], KEEP)[:KEEP]
                        score[j], kept[j] = score[j][top], kept[j][top]
            for j in range(len(cs)):
                top = np.argpartition(-score[j], KEEP)[:KEEP]
                kept[j] = kept[j][top]
            print(
                f"{name}: prefilter done ({time.time() - t:.0f} s); plant seed {ps} kept {ps in kept[-1]}", flush=True
            )
            chunks = [(j, part) for j in range(len(cs)) for part in np.array_split(kept[j], 12)]
            beams = list(pool.map(_beam, [(name, cs[j], part, held[j]) for j, part in chunks]))
            best = {}
            for (j, _), b in zip(chunks, beams, strict=True):
                if b[0] > best.get(j, (-99.0,))[0]:
                    best[j] = b
            real = max(best[j][0] for j in range(len(sets) // 2))
            null = max(best[j][0] for j in range(len(sets) // 2, len(sets)))
            found += best[len(cs) - 1][0] >= HIT
            print(
                f"{name}: real max {real:.3f}, null max {null:.3f}; real hits "
                f"{sum(best[j][0] >= HIT for j in range(len(sets) // 2))}, null hits "
                f"{sum(best[j][0] >= HIT for j in range(len(sets) // 2, len(sets)))}; plant beam "
                f"{best[len(cs) - 1][0]:.3f} ({time.time() - t:.0f} s)",
                flush=True,
            )
            for j in sorted(range(len(cs)), key=lambda j: -best[j][0])[:3]:
                print(f"   {best[j][0]:.3f} {labels[j]} seed {best[j][1]} {best[j][2]}")
    print(f"part {i}/{n}: plants found {found} of {len(r211.GENERATORS)}; finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
