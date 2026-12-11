"""Round #295: the primes, their totients and the integers below 10,000 written out as British number words in runes,
as a running key: first the ciphertext IoC each predicts, then a 30-rune prefilter and the skip beam on the eight
heads.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.prime_digit_expansions.number_words_key
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.statistics.calibration_and_nulls.lug_count_ioc import ioc
from liber_primus.statistics.language_word_lengths.number_word_likelihood import words

PRE, TOP, OFFSETS, REPS = 30, 8, 5000, 200
_P = [p for p in lp.primes(1300) if p < 10_000]
STREAMS = {
    name: np.array([r for n in ns for w in words(n=n) for r in runes(w)], dtype=np.int64)
    for name, ns in (("primes", _P), ("totients", [p - 1 for p in _P]), ("integers", range(1, 10_000)))
}
PLAIN = [[r for w in ws for r in w] for ws in lp.plain_segments()]
HELD = lp.NGram([s for n, s in enumerate(PLAIN) if n != 3])


def search(c: list[int], keys: dict[str, np.ndarray], model: lp.NGram) -> dict[str, tuple[float, str]]:
    """Prefilter each key at both signs and offsets, then decrypt the best and return scores."""
    out = {}
    for name, k in keys.items():
        win = np.lib.stride_tricks.sliding_window_view(k[: OFFSETS + PRE - 1], PRE)
        for sign in (1, -1):
            pre = model.score_batch((np.array(c[:PRE])[None, :] - sign * win) % lp.N)
            best = (-99.0, "")
            for j in np.argpartition(-pre, TOP)[:TOP]:
                sc, p = decrypt(c, k=k[int(j) :], off=0, sign=sign, model=model)
                if sc > best[0]:
                    best = (sc, f"offset {int(j)} :: {lp.latin(p[:30])}")
            out[f"{name}, sign {sign:+d}"] = best
    return out


def _work(item: tuple[int, list[int], list[int], dict[str, np.ndarray]]) -> list[tuple]:
    i, c, cn, keys = item
    real, null = search(c=c, keys=keys, model=d2.MODEL), search(c=cn, keys=keys, model=d2.MODEL)
    return [(real[k][0], null[k][0], k, i, real[k][1]) for k in real]


def main() -> None:
    """Compare each stream's predicted ciphertext IoC with the real one, then search the heads."""
    rng = np.random.default_rng(295)
    real = np.concatenate([np.array([r for w in lp.segments()[i][0] for r in w]) for i in lp.UNSOLVED])
    plain = [r for ws in lp.plain_segments() for w in ws for r in w]
    plain = (plain * (len(real) // len(plain) + 1))[: len(real)]
    n, measured = int(len(real) * 1.1), ioc(real)
    uni = [ioc(np.array(k1.encipher(plain=plain, k=rng.integers(0, lp.N, n), off=0))) for _ in range(REPS)]
    lo, hi = np.quantile(uni, [0.01, 0.99])
    print(f"python {sys.version.split()[0]}; lengths { {k: len(v) for k, v in STREAMS.items()} }; IoC {measured:.4f}")
    print(f"   control (uniform key): band {lo:.4f}-{hi:.4f}; contains measured {lo <= measured <= hi}", flush=True)
    alive = {}
    for name, k in STREAMS.items():
        long = np.concatenate([k] * (2 * n // len(k) + 2))
        sims = [ioc(np.array(k1.encipher(plain=plain, k=long, off=int(rng.integers(0, len(k)))))) for _ in range(REPS)]
        q1 = float(np.quantile(sims, 0.01))
        print(f"   {name}: simulated IoC 1st percentile {q1:.4f}, median {np.median(sims):.4f}; killed {q1 > measured}")
        if q1 <= measured:
            alive[name] = k
    if not alive:
        print("#295 number-word keys: every stream killed by IoC")
        return
    k = STREAMS["primes"][777:]
    ctrl = search(c=k1.encipher(plain=PLAIN[3][: d2.HEAD], k=k, off=0), keys={"primes": STREAMS["primes"]}, model=HELD)
    ctrl_sc = ctrl["primes, sign +1"][0]
    print(f"   search control {ctrl_sc:.3f}; streams searched {list(alive)}", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for rs in pool.map(_work, [(i, c, cn, alive) for i, c, cn in d2.CIPHERS]) for r in rs]
    k1.report(label=f"#295 number-word running keys, skip rule ({len(rows)} searches)", rows=rows, ctrl=ctrl_sc)


if __name__ == "__main__":
    main()
