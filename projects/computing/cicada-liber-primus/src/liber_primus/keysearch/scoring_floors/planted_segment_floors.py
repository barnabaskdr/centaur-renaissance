"""Roadmap #020.1, #020.3 and #020.4 on round #019's planted segment: the score's gradient and search floor at longer
head lengths, a dictionary word share against the trigram score as a partial-credit signal, and the prime gate as a
locator and repairer of wrong key runes.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.planted_segment_floors
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.artefact_keys.loose_ends_as_instructions import is_prime
from liber_primus.keysearch.cribs_and_gates import prime_sentence_gate as w2
from liber_primus.keysearch.scoring_floors import search_closeness_calibration as x1
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

FRACTIONS = x1.FRACTIONS
TRIALS = 20
WRONG = 1000
LENGTHS = (200, 400, None)  # segment 4 holds 755 runes, so an 800-rune head is its whole text
LOCATOR_F = 0.98
LOCATOR_TRIALS = 50


@cache
def setting() -> tuple[list[int], list[int], lp.NGram, np.ndarray, list[int]]:
    """Return segment 4's plaintext, its ciphertext under the Urizen key at #019.1's offset, model, key, word cuts."""
    words = lp.segments()[4][0]
    plain = [r for w in words for r in w]
    m = lp.NGram([[r for w in ws for r in w] for n, ws in enumerate(lp.plain_segments()) if n != 3])
    k = k1.text_streams()["Blake, Book of Urizen :: phi(prime)"]
    return plain, k1.encipher(plain=plain, k=k, off=x1.OFF), m, k, [len(w) for w in words]


@cache
def dictionary() -> frozenset[tuple[int, ...]]:
    """Return the set of known words as rune tuples from every text."""
    return frozenset(tuple(w) for t in k1.texts().values() for w in t)


def word_share(p: list[int], *, lengths: list[int]) -> float:
    """Return the share of the plaintext's words, cut at the given lengths, found in the dictionary."""
    cuts = np.cumsum(lengths)
    ws = [tuple(x) for x in np.split(np.array(p), cuts[cuts < len(p)]) if len(x)]
    return float(np.mean([w in dictionary() for w in ws]))


def _trial(job: tuple[int | None, float, int]) -> tuple[float, float]:
    n, f, seed = job
    _plain, c, m, k, lengths = setting()
    c = c[:n] if n else c
    rng = np.random.default_rng(seed)
    kk = x1.corrupt(k=k, f=f, lo=x1.OFF, hi=x1.OFF + 2 * len(c) + 8, rng=rng)
    sc, p = decrypt(c, k=kk, off=x1.OFF, sign=1, model=m)
    return sc, word_share(p=list(p), lengths=lengths)


def floors(name: str, *, means: np.ndarray, sds: np.ndarray, wrong_max: float) -> str:
    """Return the single-decryption and search floors as a line of text."""
    single = next((f for f, mu in zip(FRACTIONS, means, strict=True) if mu > means[0] + 2 * sds[0]), None)
    search = next((f for f, mu in zip(FRACTIONS, means, strict=True) if mu > wrong_max), None)
    return f"{name}: single-decryption floor {single}, search floor {search} (max of {WRONG} wrong {wrong_max:.3f})"


def y1_y3(pool: ProcessPoolExecutor) -> None:
    """Print the trigram and word-share curves and floors per head length."""
    print(f"Y1/Y3 curves ({TRIALS} trials per f) and floors against {WRONG} wrong decryptions")
    for n in LENGTHS:
        rows = []
        for f in FRACTIONS:
            r = np.array(list(pool.map(_trial, [(n, float(f), 1000 * int(f * 10) + t) for t in range(TRIALS)])))
            rows.append((r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean(), r[:, 1].std()))
        wrong = np.array(list(pool.map(_trial, [(n, 0.0, 10**6 + t) for t in range(WRONG)], chunksize=20)))
        a = np.array(rows)
        label = n or len(setting()[1])
        curve = " ".join(f"{f:.1f}:{mu:.3f}" for f, mu in zip(FRACTIONS, a[:, 0], strict=True))
        words = " ".join(f"{f:.1f}:{mu:.3f}" for f, mu in zip(FRACTIONS, a[:, 2], strict=True))
        print(f"   head {label}: trigram {curve}")
        print(f"   head {label}: dictionary words {words}")
        print(f"      {floors('trigram', means=a[:, 0], sds=a[:, 1], wrong_max=float(wrong[:, 0].max()))}")
        print(f"      {floors('dictionary', means=a[:, 2], sds=a[:, 3], wrong_max=float(wrong[:, 1].max()))}")


def y4() -> None:
    """Measure how well the prime gate locates and repairs wrong key runes."""
    plain, c, m, k, _ = setting()
    lengths = w2.sentence_lengths(4)
    rng = np.random.default_rng(3301)
    tp = fp = fn = fixed = broken = 0
    for _ in range(LOCATOR_TRIALS):
        kk = x1.corrupt(k=k, f=LOCATOR_F, lo=x1.OFF, hi=x1.OFF + 2 * len(c) + 8, rng=rng)
        _, p = decrypt(c, k=kk, off=x1.OFF, sign=1, model=m)
        p = np.array(p)
        bounds = np.r_[0, np.cumsum(lengths)]
        for a, b in itertools.pairwise(bounds):
            wrong = bool((p[a:b] != np.array(plain[a:b])).any())
            nonprime = not is_prime(t3.gsum(list(p[a:b])))
            tp += wrong and nonprime
            fp += nonprime and not wrong
            fn += wrong and not nonprime
            if nonprime:
                best = None
                for i in range(a, b):
                    for r in range(lp.N):
                        if r == p[i]:
                            continue
                        q = p[a:b].copy()
                        q[i - a] = r
                        if is_prime(t3.gsum(list(q))):
                            sc = m.score(np.r_[p[max(a, i - 2) : i], r, p[i + 1 : min(b, i + 3)]])
                            if best is None or sc > best[0]:
                                best = (sc, i, r)
                if best:
                    _, i, r = best
                    fixed += p[i] != plain[i] and r == plain[i]
                    broken += p[i] == plain[i]
    print(
        f"Y4 locator at {LOCATOR_F:.0%} of the key, {LOCATOR_TRIALS} trials of {len(lengths)} sentences: "
        f"precision {tp / max(tp + fp, 1):.3f}, recall {tp / max(tp + fn, 1):.3f}; repair fixed {fixed} wrong runes, "
        f"broke {broken} right ones"
    )


def main() -> None:
    """Run the prime-gate locator, then the curves over a process pool."""
    print(f"python {sys.version.split()[0]}; segment 4 runes {len(setting()[1])}; dictionary words {len(dictionary())}")
    y4()
    with ProcessPoolExecutor(max_workers=12) as pool:
        y1_y3(pool)


if __name__ == "__main__":
    main()
