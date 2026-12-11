"""Round #301: each sentence of segments 7–15 keyed by its own prime seed below 30,000 under Perl drand48, glibc rand
or a SHA-256 counter, a 30-rune prefilter then the skip beam on the eight best seeds, beside permuted copies.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prng_sweeps.sentence_prime_seeds
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.prng_sweeps import seed_sweep_cost as r211
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt, dshuffle

PRE, TOP, LIMIT, PLEN = 30, 8, 30_000, 66
_SIEVE = np.ones(LIMIT, dtype=bool)
_SIEVE[:2] = False
for _q in range(2, 174):
    if _SIEVE[_q]:
        _SIEVE[_q * _q :: _q] = False
SEEDS = np.flatnonzero(_SIEVE)
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])
TEXTS = lp.IDDQD.read_text(encoding="utf-8")
TEXTS = TEXTS[TEXTS.index("\n\n", TEXTS.index("Page")) :].split("$")[:-1]


def sentences() -> list[list[int]]:
    """Return the rune lists of every unsolved-segment sentence with at least PRE runes."""
    out = []
    for i in lp.UNSOLVED:
        for s in TEXTS[i].replace("/", "").split("."):
            rs = [lp.IDX[c] for w in re.split(r"[-&%§,;:\"]+", s) for c in w if c in lp.IDX]
            if len(rs) >= PRE:
                out.append(rs)
    return out


def sha(seeds: np.ndarray, n: int) -> np.ndarray:
    """Return SHA-256 counter key rows for the seeds, bytes below 232 reduced mod 29."""
    out = np.empty((len(seeds), n), dtype=np.int64)
    for j, s in enumerate(seeds):
        raw = d2.stream(str(int(s)).encode(), "sha256", "counter", 2 * n)
        out[j] = [b % lp.N for b in raw if b < 232][:n]
    return out


GENERATORS = {**r211.GENERATORS, "sha256 counter mod 29": sha}


def best(c: list[int], keys: np.ndarray, model: lp.NGram) -> tuple[float, str]:
    """Prefilter all seed keys on a sentence, then decrypt the best and return the top score."""
    pre = r211.prefilter(c=np.array(c[:PRE]), k=keys[:, :PRE], model=model)
    out = (-99.0, "")
    for j in np.argpartition(-pre, TOP)[:TOP]:
        for sign in (1, -1):
            sc, p = decrypt(c, k=keys[j], off=0, sign=sign, model=model)
            if sc > out[0]:
                out = (sc, f"seed {int(SEEDS[j])} sign {sign:+d} :: {lp.latin(p[:30])}")
    return out


def _work(item: tuple[str, int, list[list[int]], list[list[int]]]) -> list[tuple]:
    name, klen, real, null = item
    keys = GENERATORS[name](SEEDS, klen)
    rows = []
    for n, (c, cn) in enumerate(zip(real, null, strict=True)):
        r, nl = best(c=c, keys=keys, model=d2.MODEL), best(c=cn, keys=keys, model=d2.MODEL)
        rows.append((r[0], nl[0], name, n, r[1]))
    return rows


def main() -> None:
    """Plant controls per generator, then search every sentence and its permuted copy."""
    rng = np.random.default_rng(301)
    real = sentences()
    null = [list(dshuffle(np.array(c), rng=rng)) for c in real]
    klen = 2 * max(map(len, real)) + 8
    scores = []
    for name, gen in GENERATORS.items():
        for part in range(3):
            seed = int(rng.choice(SEEDS))
            k = gen(np.array([seed]), klen)[0]
            c = k1.encipher(plain=PLAIN[3][part * PLEN : (part + 1) * PLEN], k=k, off=0)
            sc = best(c=c, keys=gen(SEEDS, klen), model=HELD)[0]
            scores.append(sc)
            print(f"   plant {name} part {part} seed {seed}: {sc:.3f}", flush=True)
    print(
        f"python {sys.version.split()[0]}; sentences {len(real)}; seeds {len(SEEDS)}; plants found {sum(s >= k1.HIT for s in scores)} of 9"
    )
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(g, klen, real, null) for g in GENERATORS]) for r in rs]
    # the fifth-best plant reaches the line exactly when the gate of 5 of 9 passes
    k1.report(label=f"#301 a prime seed per sentence ({len(rows)} searches)", rows=rows, ctrl=sorted(scores)[-5])


if __name__ == "__main__":
    main()
