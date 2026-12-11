"""Roadmap #019: how close each search came. The trigram score and the prime gate are calibrated against the share of
key correct on a planted segment, every logged family's real and null maxima are placed on that curve, and near-miss
seeds of the hash and generator families are checked for shared key runes.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.search_closeness_calibration
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.cribs_and_gates import prime_sentence_gate as w2
from liber_primus.keysearch.hash_and_cipher_keys import era_stream_ciphers as e3
from liber_primus.keysearch.prng_era_generators import era_prngs_book_seeds as e2
from liber_primus.keysearch.shared_engines import hash_derived_keys as d2
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.keysearch.shared_engines.skip_key_decoder import decrypt

FRACTIONS = np.round(np.arange(0, 1.01, 0.1), 1)
TRIALS = 50
GATE_TRIALS = 20
OFF = 4000
OUT = lp.RESULTS
SUMMARY = re.compile(r"^(.*?): .*?real max (-?\d+\.\d+), null max (-?\d+\.\d+)")


def corrupt(k: np.ndarray, f: float, lo: int, hi: int, rng: np.random.Generator) -> list[int]:
    """Return the key with each position in [lo, hi) kept with probability f, else shifted randomly."""
    out = k.copy()
    bad = np.arange(lo, hi)[rng.random(hi - lo) >= f]
    out[bad] = (out[bad] + rng.integers(1, lp.N, len(bad))) % lp.N
    return list(out)


def x1(rng: np.random.Generator) -> np.ndarray:
    """Calibrate the score against the share of key correct on a planted segment 4 head."""
    seg4 = [r for w in lp.segments()[4][0] for r in w]
    m = lp.NGram([[r for w in ws for r in w] for n, ws in enumerate(lp.plain_segments()) if n != 3])
    k = k1.text_streams()["Blake, Book of Urizen :: phi(prime)"]
    off = OFF if len(k) > OFF + 2 * len(seg4) else 0
    head = seg4[: k1.HEAD]
    c = k1.encipher(plain=head, k=k, off=off)
    print(f"X1 score against the share of key correct (segment 4 head, {TRIALS} trials; key offset {off})")
    means = []
    for f in FRACTIONS:
        sc, rec = [], []
        for _ in range(TRIALS):
            s, p = decrypt(c, k=corrupt(k=k, f=f, lo=off, hi=off + 2 * len(c) + 8, rng=rng), off=off, sign=1, model=m)
            sc.append(s)
            rec.append(float(np.mean(np.array(p) == np.array(head))))
        means.append((np.mean(sc), np.std(sc)))
        print(f"   f {f:.1f}: score {np.mean(sc):.3f} (sd {np.std(sc):.3f}); plaintext recovered {np.mean(rec):.3f}")
    curve = np.array(means)
    floor = next((f for f, (mu, _) in zip(FRACTIONS, curve, strict=True) if mu > curve[0, 0] + 2 * curve[0, 1]), None)
    print(f"   floor: the first f whose mean exceeds f 0 by 2 sd is {floor}")
    c = k1.encipher(plain=seg4, k=k, off=off)
    lengths = w2.sentence_lengths(4)
    print(f"X1 prime gate on segment 4's whole text ({len(lengths)} sentences, {GATE_TRIALS} trials)")
    for f in FRACTIONS:
        shares, ps = [], []
        for _ in range(GATE_TRIALS):
            _, p = decrypt(c, k=corrupt(k=k, f=f, lo=off, hi=off + 2 * len(c) + 8, rng=rng), off=off, sign=1, model=m)
            kk, n, pv = w2.gate(plain=list(p), lengths=lengths)
            shares.append(kk / n)
            ps.append(pv)
        print(f"   f {f:.1f}: prime share {np.mean(shares):.3f}; median p {np.median(ps):.3g}")
    return curve[:, 0]


def equivalent(score: float, *, curve: np.ndarray) -> str:
    """Return the key share whose mean score matches the given score, as text."""
    mono = np.maximum.accumulate(curve)
    if score <= mono[0]:
        return "≤ 0.0"
    return f"{float(np.interp(score, mono, FRACTIONS)):.2f}"


def x2(curve: np.ndarray) -> None:
    """Place every logged family's real and null maxima on the calibration curve."""
    rows = []
    for log in sorted(OUT.glob("*/*.out")):
        for line in log.read_text(encoding="utf-8").splitlines():
            if m := SUMMARY.match(line):
                real, null = float(m.group(2)), float(m.group(3))
                rows.append((real - null, real, null, f"{log.parent.name}/{log.stem}", m.group(1).strip()[:70]))
    print(f"X2 families placed on X1's curve ({len(rows)} summary lines; f 0 mean {curve[0]:.3f}, f 1 {curve[-1]:.3f})")
    for gap, real, null, log, label in sorted(rows, reverse=True):
        print(
            f"   gap {gap:+.3f}: real {real:.3f} (f {equivalent(real, curve=curve)}), null {null:.3f} "
            f"(f {equivalent(null, curve=curve)}) | {log} | {label}"
        )
    gaps = np.array([r[0] for r in rows])
    print(f"   real above null in {int((gaps > 0).sum())} of {len(gaps)}; mean gap {gaps.mean():+.4f}")


def agreement(a: list[int], *, b: list[int]) -> tuple[float, float]:
    """Return the aligned and best-shifted rune agreement of two key streams."""
    n = min(len(a), len(b), 2000)
    x, y = np.array(a[:n]), np.array(b[:n])
    shifted = max(float(np.mean(x[s:] == y[: n - s])) for s in range(1, 33))
    return float(np.mean(x == y)), shifted


def x3() -> None:
    """Measure key-rune agreement between neighbouring seeds of the hash and generator families."""
    pairs = {
        "3301 / 3302": (b"3301", b"3302"),
        "phrase, last letter changed": (b"LIBER PRIMUS IS THE WAY", b"LIBER PRIMUS IS THE WAX"),
    }
    print(f"X3 key-rune agreement between neighbouring seeds (chance {1 / lp.N:.4f}); aligned, best shift 1-32")
    for label, (a, b) in pairs.items():
        for fam, gen in (("D2", d2.keys), ("E3", e3.keys)):
            ka, kb = dict(gen(a)), dict(gen(b))
            ag = [agreement(ka[n], b=kb[n]) for n in ka]
            print(
                f"   {fam} {label}: {len(ag)} streams; aligned mean {np.mean([x for x, _ in ag]):.4f}, max {max(x for x, _ in ag):.4f}, "
                f"shifted max {max(y for _, y in ag):.4f}"
            )
    ka, kb = dict(e2.keys(seed=3301)), dict(e2.keys(seed=3302))
    for n in ka:
        x, y = agreement(ka[n], b=kb[n])
        print(f"   E2 {n} 3301 / 3302: aligned {x:.4f}, shifted max {y:.4f}")


def main() -> None:
    """Run the calibration, place the families on it, then compare neighbouring seeds."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}; fractions {FRACTIONS.tolist()}")
    curve = x1(rng)
    x2(curve)
    x3()


if __name__ == "__main__":
    main()
