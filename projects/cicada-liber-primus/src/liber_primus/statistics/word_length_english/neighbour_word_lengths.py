"""Roadmap #063: the length after LP2's short words, LP2's word-length residuals against English, and whether
separators jittered by one rune make Pride and Prejudice match LP2's final-word shift, lengths and lag-1.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.neighbour_word_lengths
"""

import sys

import numpy as np
from scipy.stats import ttest_ind

from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.word_length_english import function_word_signatures as bo

SAMPLES = 200
SENTENCES = 168
POWER = 0.8
ALPHA = 0.01
SHORT = 2
TOP = 11
FLAG = 3.0
QS = np.round(np.arange(0, 1.01, 0.1), 1)


def after_short(runs: list[list[int]]) -> tuple[float, float]:
    """Return the length after a word of SHORT runes or fewer minus the mean length, and the Welch p."""
    after = np.array([r[j + 1] for r in runs for j in range(len(r) - 1) if r[j] <= SHORT])
    flat = np.array([w for r in runs for w in r])
    return float(after.mean() - flat.mean()), float(ttest_ind(after, flat).pvalue)


def neighbours(lp2, *, eng, rng) -> None:
    """Test the length after LP2 short words against English samples."""
    ref = after_short(eng)
    hits = 0
    for _ in range(SAMPLES):
        d, p = after_short([eng[i] for i in rng.choice(len(eng), size=SENTENCES, replace=False)])
        hits += p < ALPHA and np.sign(d) == np.sign(ref[0])
    d, p = after_short(lp2)
    present = p < ALPHA and np.sign(d) == np.sign(ref[0])
    print(f"BP1 length after a word of {SHORT} runes or fewer: P&P {ref[0]:+.3f}; LP2 {d:+.3f} (p {p:.3f})")
    print(f"   power {hits / SAMPLES:.2f}; present {present}; erased {not present and hits / SAMPLES >= POWER}")


def counts(x) -> np.ndarray:
    """Return the capped word-length counts."""
    return np.bincount(np.minimum(np.asarray(x), TOP), minlength=TOP + 1)[1:].astype(float)


def residuals(lp2, *, eng) -> None:
    """Print the standardised residuals of LP2 lengths against English."""
    obs = counts([w for r in lp2 for w in r])
    own, msgs = bo.english_3301()
    labels = [str(k) for k in range(1, TOP)] + [f"{TOP}+"]
    print(f"BP2 standardised residuals of LP2's lengths ({int(obs.sum())} words); |residual| {FLAG} or more flagged")
    for name, ref in (
        ("Pride and Prejudice", counts([w for r in eng for w in r])),
        ("3301's English", counts(own + msgs)),
    ):
        exp = ref / ref.sum() * obs.sum()
        res = (obs - exp) / np.sqrt(exp)
        print(f"   {name}: " + ", ".join(f"{a} {r:+.1f}" for a, r in zip(labels, res, strict=True)))
        flagged = [f"{a} ({r:+.1f})" for a, r in zip(labels, res, strict=True) if abs(r) >= FLAG]
        print(f"   flagged {flagged or 'none'}")


def jitter(eng: list[list[int]], *, q: float, rng) -> list[list[int]]:
    """Return the sentences with each word separator moved one rune left or right with probability q."""
    flat = [w for r in eng for w in r]
    ends = set(np.cumsum([len(r) for r in eng]) - 1)
    move = rng.random(len(flat) - 1) < q
    step = rng.choice((-1, 1), size=len(flat) - 1)
    for j in np.flatnonzero(move):
        a, b = flat[j] + step[j], flat[j + 1] - step[j]
        if a > 0 and b > 0:
            flat[j], flat[j + 1] = a, b
    out, cur = [], []
    for j, w in enumerate(flat):
        cur.append(w)
        if j in ends:
            out.append(cur)
            cur = []
    return out


def stats(runs: list[list[int]], dist: np.ndarray) -> tuple[float, float, float]:
    """Return the final-word shift, short-word neighbour and fit statistics of runs."""
    fin = np.array([r[-1] for r in runs], float)
    oth = np.array([w for r in runs for w in r[:-1]], float)
    obs = counts([w for r in runs for w in r])
    exp = dist / dist.sum() * obs.sum()
    m = exp > 0
    chi = float(((obs[m] - exp[m]) ** 2 / exp[m]).sum() / (m.sum() - 1))
    return float(fin.mean() - oth.mean()), chi, bj.lag1(np.array([w for r in runs for w in r], float))


def jittered(lp2, *, eng, rng) -> None:
    """Test whether jittered separators make English match the LP2 statistics."""
    print("BP3 jittered separators on P&P (LP2 value; samples' 2.5-97.5% range, chi/df 95th percentile):")
    fits = []
    for q in QS:
        jit = jitter(eng, q=float(q), rng=rng)
        dist = counts([w for r in jit for w in r])
        sims = np.array(
            [stats([jit[i] for i in rng.choice(len(jit), size=SENTENCES, replace=False)], dist) for _ in range(SAMPLES)]
        )
        real = stats(lp2, dist)
        lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
        top = np.percentile(sims[:, 1], 95)
        ok = (lo[0] <= real[0] <= hi[0], real[1] <= top, lo[2] <= real[2] <= hi[2])
        if all(ok):
            fits.append(float(q))
        print(
            f"   q {q:.1f}: shift {real[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}] {ok[0]}; chi/df {real[1]:.1f} "
            f"(<= {top:.1f}) {ok[1]}; lag-1 {real[2]:+.3f} [{lo[2]:+.3f}, {hi[2]:+.3f}] {ok[2]}"
        )
    print(f"   control q 0 fits {0.0 in fits}; fitting q {fits or 'none'}; jitter excluded {not fits}")


def main() -> None:
    """Run the neighbour, residual and jitter tests."""
    rng = np.random.default_rng(3301)
    lp2, eng = bj.runs(segs=lp.UNSOLVED), bj.english()
    print(f"python {sys.version.split()[0]}; samples {SAMPLES}; runs LP2 {len(lp2)}, P&P {len(eng)}")
    neighbours(lp2=lp2, eng=eng, rng=rng)
    residuals(lp2=lp2, eng=eng)
    jittered(lp2=lp2, eng=eng, rng=rng)


if __name__ == "__main__":
    main()
