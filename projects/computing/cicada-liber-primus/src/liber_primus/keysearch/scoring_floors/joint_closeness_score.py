"""Roadmap #137: a joint closeness score on #020's planted segment 4: the trigram score, the dictionary word share and
the prime sentence-sum gate, each standardised on 1,000 wrong decryptions and summed, against the trigram score
alone. Keys are corrupted by scattered wrong runes and by correct 50-rune stretches between wrong ones.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.joint_closeness_score
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.cribs_and_gates import prime_sentence_gate as w2
from liber_primus.keysearch.scoring_floors import planted_segment_floors as y1
from liber_primus.keysearch.scoring_floors import search_closeness_calibration as x1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

FRACTIONS, TRIALS, WRONG, BLOCK = x1.FRACTIONS, 20, 1000, 50
NAMES = ("trigram", "dictionary", "prime", "joint")


def blocks(k: np.ndarray, f: float, lo: int, hi: int, rng: np.random.Generator) -> list[int]:
    """Return the key with each 50-rune stretch of lo..hi kept with probability f, else every rune in it changed."""
    out = k.copy()
    for a in range(lo, hi, BLOCK):
        if rng.random() >= f:
            b = min(a + BLOCK, hi)
            out[a:b] = (out[a:b] + rng.integers(1, lp.N, b - a)) % lp.N
    return list(out)


def _trial(job: tuple[str, float, int]) -> tuple[float, float, float]:
    kind, f, seed = job
    _, c, m, k, lengths = y1.setting()
    rng = np.random.default_rng(seed)
    bad = x1.corrupt if kind == "scattered" else blocks
    sc, p = decrypt(c, k=bad(k=k, f=f, lo=x1.OFF, hi=x1.OFF + 2 * len(c) + 8, rng=rng), off=x1.OFF, sign=1, model=m)
    _, _, pval = w2.gate(plain=list(p), lengths=w2.sentence_lengths(4))
    return sc, y1.word_share(p=list(p), lengths=lengths), -np.log10(max(pval, 1e-300))


def _z(rows: np.ndarray, *, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (rows - mu) / sd
    return np.c_[rows, z.sum(axis=1)]


def main() -> None:
    """Standardise each score on wrong decryptions and compare the joint and trigram floors."""
    n, sentences = len(y1.setting()[1]), len(w2.sentence_lengths(4))
    print(f"python {sys.version.split()[0]}; segment 4 runes {n}; sentences {sentences}")
    with ProcessPoolExecutor(max_workers=12) as pool:
        wrong = np.array(list(pool.map(_trial, [("scattered", 0.0, 10**6 + t) for t in range(WRONG)], chunksize=20)))
        mu, sd = wrong.mean(axis=0), wrong.std(axis=0)
        wrong = _z(rows=wrong, mu=mu, sd=sd)
        top = wrong.max(axis=0)
        print("wrong maxima: " + ", ".join(f"{n} {t:.3f}" for n, t in zip(NAMES, top, strict=True)))
        for kind in ("scattered", "blocks"):
            means = []
            for f in FRACTIONS:
                jobs = [(kind, float(f), 1000 * int(f * 10) + t) for t in range(TRIALS)]
                r = _z(rows=np.array(list(pool.map(_trial, jobs))), mu=mu, sd=sd)
                means.append(r.mean(axis=0))
                print(
                    f"   {kind} f {f:.1f}: "
                    + ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, r.mean(axis=0), strict=True))
                )
            a = np.array(means)
            for j, n in enumerate(NAMES):
                floor = next((float(f) for f, v in zip(FRACTIONS, a[:, j], strict=True) if v > top[j]), None)
                print(f"{kind}: {n} search floor {floor}")


if __name__ == "__main__":
    main()
