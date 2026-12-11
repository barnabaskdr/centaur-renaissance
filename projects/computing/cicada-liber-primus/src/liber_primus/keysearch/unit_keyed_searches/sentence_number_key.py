"""Round #475: each sentence keyed from a number S below 30,000, as 1/S in base 29 or g^n mod S read mod 29. A long
reciprocal needs a prime S, a working reason for prime sums; S free covers any unit's sum. Heads of 200 runes.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.unit_keyed_searches.sentence_number_key
"""

import os
from concurrent.futures import ProcessPoolExecutor
from math import gcd

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_sweeps import seed_sweep_cost as r211
from liber_primus.keysearch.prng_sweeps.sentence_prime_seeds import HELD, LIMIT, PLAIN, PRE, SEEDS, sentences
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle

N, KLEN, KEEP, PLEN = lp.N, d2.HEAD + 60, 2048, 91
ALL = np.array([s for s in range(2, LIMIT) if s % N], dtype=np.int64)


def root(p: int) -> int:
    """Return the smallest primitive root of the prime p."""
    fs = {q for q in range(2, int(p**0.5) + 1) if (p - 1) % q == 0 and all(q % r for r in range(2, q))}
    fs |= {(p - 1) // q for q in fs}
    return next(g for g in range(2, p) if all(pow(g, (p - 1) // q, p) != 1 for q in fs))


def reciprocal() -> tuple[np.ndarray, np.ndarray]:
    """Return every S and its base-29 reciprocal digits."""
    k, r = np.empty((len(ALL), KLEN), dtype=np.int64), np.ones(len(ALL), dtype=np.int64)
    for t in range(KLEN):
        r = r * N
        k[:, t], r = r // ALL, r % ALL
    return ALL, k


def powers(gs: np.ndarray, ss: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the moduli and the key digits of successive powers of g mod S, read mod 29."""
    k, x = np.empty((len(ss), KLEN), dtype=np.int64), gs.copy()
    for t in range(KLEN):
        k[:, t], x = x % N, x * gs % ss
    return ss, k


def power(g: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the moduli above g coprime to it and their power-digit keys for base g."""
    ss = np.array([s for s in ALL.tolist() if s > g and gcd(g, s) == 1], dtype=np.int64)
    return powers(np.full(len(ss), g, dtype=np.int64), ss)


def least() -> tuple[np.ndarray, np.ndarray]:
    """Return the prime moduli and their power-digit keys for the least primitive root."""
    ss = SEEDS[(SEEDS > 3) & (SEEDS % N != 0)].astype(np.int64)
    return powers(np.array([root(int(p)) for p in ss], dtype=np.int64), ss)


FORMS = {"1/S base 29": reciprocal, "2^n mod S": lambda: power(2), "3^n mod S": lambda: power(3), "g^n mod S": least}


def best(c: list[int], ss: np.ndarray, keys: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Prefilter the keys at several windows, then skip-decode the top picks at both signs."""
    a, out = np.array(c), (-99.0, "")
    picks = set()
    for w in range(0, 61, 15):
        for b in range(w // 15 + 1):
            if len(a) >= w + PRE:
                pre = r211.prefilter(c=a[w : w + PRE], k=keys[:, w - b : w - b + PRE], model=model)
                picks |= {int(j) for j in np.argpartition(-pre, KEEP)[:KEEP]}
    for j in picks:
        for sign in (1, -1):
            sc, p = decrypt(c, k=keys[j], off=0, sign=sign, model=model)
            if sc > out[0]:
                out = (float(sc), f"S {int(ss[j])} sign {sign:+d} :: {lp.latin(p[:30])}")
    return out


def _work(item: tuple) -> list[tuple]:
    name, first, real, null = item
    ss, keys = FORMS[name]()
    rows = []
    for n, (c, cn) in enumerate(zip(real, null, strict=True)):
        r, nl = best(c, ss, keys, d2.MODEL), best(cn, ss, keys, d2.MODEL)
        rows.append((r[0], nl[0], name, first + n, r[1]))
    return rows


def _plants(item: tuple) -> list[float]:
    name, seed = item
    rng, out = np.random.default_rng(seed), []
    ss, keys = FORMS[name]()
    for _ in range(10):
        t, j = int(rng.integers(0, len(PLAIN[3]) - PLEN)), int(rng.integers(len(ss) // 2, len(ss)))
        c = k1.encipher(plain=PLAIN[3][t : t + PLEN], k=keys[j], off=0)
        out.append(best(c, ss, keys, HELD)[0])
    return out


def main() -> None:
    """Plant controls per key form, then search every sentence head and permuted copy over a pool."""
    rng = np.random.default_rng(475)
    real = [c[: d2.HEAD] for c in sentences()]
    null = [list(dshuffle(np.array(c), rng=rng)) for c in real]
    print(f"sentences {len(real)}", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(_plants, [(n, 475 + i) for i, n in enumerate(FORMS)]))
        for n, r in zip(FORMS, runs, strict=True):
            print(f"controls {n}: {sum(x >= k1.HIT for x in r)} of 10, {sorted(round(x, 3) for x in r)}", flush=True)
        if os.environ.get("CONTROLS_ONLY"):
            return
        jobs = [(n, j, real[j : j + 8], null[j : j + 8]) for n in FORMS for j in range(0, len(real), 8)]
        rows = [r for part in pool.map(_work, jobs) for r in part]
    k1.report(label=f"#475 sentence keys from a sum ({len(rows)} searches)", rows=rows, ctrl=max(max(r) for r in runs))


if __name__ == "__main__":
    main()
