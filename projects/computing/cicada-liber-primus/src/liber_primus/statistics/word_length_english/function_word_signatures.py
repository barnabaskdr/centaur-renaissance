"""Roadmap #062: one-rune function-word signatures in LP2 against English, the neighbour alternation of 3301's pooled
English, and how far a per-sentence word scramble lowers the searches' trigram score.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.function_word_signatures
"""

import re
import sys

import numpy as np
from scipy.stats import fisher_exact, ttest_ind

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import cipher_family_search as search
from liber_primus.core import gematria as lp
from liber_primus.statistics.sentence_periods import final_word_shift_segments as bl
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh

SAMPLES = 200
SENTENCES = 168
POWER = 0.8
ALPHA = 0.01
SHUFFLES = 2_000
WINDOW = 200
HIT = -4.50


def signatures(runs: list[list[int]]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (final one-rune share minus other share, Fisher p) and (length after a one-rune word minus mean, p)."""
    fin = np.array([r[-1] for r in runs])
    oth = np.array([w for r in runs for w in r[:-1]])
    table = [[int(np.sum(fin == 1)), int(np.sum(fin != 1))], [int(np.sum(oth == 1)), int(np.sum(oth != 1))]]
    a = (float(np.mean(fin == 1) - np.mean(oth == 1)), float(fisher_exact(table).pvalue))
    after = np.array([r[j + 1] for r in runs for j in range(len(r) - 1) if r[j] == 1])
    flat = np.array([w for r in runs for w in r])
    b = (float(after.mean() - flat.mean()), float(ttest_ind(after, flat).pvalue))
    return a, b


def function_words(lp2, *, eng, rng) -> None:
    """Test the one-rune function-word signatures of LP2 against English samples."""
    hits = np.zeros(2)
    ref = signatures(eng)
    for _ in range(SAMPLES):
        pick = [eng[i] for i in rng.choice(len(eng), size=SENTENCES, replace=False)]
        for k, (d, p) in enumerate(signatures(pick)):
            hits[k] += p < ALPHA and np.sign(d) == np.sign(ref[k][0])
    power = hits / SAMPLES
    real = signatures(lp2)
    names = ("one-rune final share", "length after a one-rune word")
    print("BO1 function-word signatures (difference, p):")
    present = []
    for k, name in enumerate(names):
        ok = real[k][1] < ALPHA and np.sign(real[k][0]) == np.sign(ref[k][0])
        present.append(ok)
        print(
            f"   {name}: P&P {ref[k][0]:+.3f}; LP2 {real[k][0]:+.3f} (p {real[k][1]:.3f}); power {power[k]:.2f}; "
            f"present {ok}"
        )
    print(f"   both erased {not any(present) and bool(np.all(power >= POWER))}")


def english_3301() -> tuple[list[int], list[int]]:
    """Return the word lengths of 3301's own LP1 prose and of its signed messages' lower-case sentences."""
    own = [w for r in bj.runs(segs=[i for i in bh.LP1 if i != bh.KOAN]) for w in r]
    msgs = []
    for chunks in bl.messages(lower=True).values():
        for c in chunks:
            for s in re.split(r"[.!?]", c):
                alpha = [t for t in re.findall(r"\S+", s) if re.fullmatch(r"[A-Za-z']+", t)]
                alpha = [t for t in alpha if any(ch.islower() for ch in t)]
                if len(alpha) >= bl.MIN_WORDS:
                    msgs += [len(w) for w in e6.words(text=" ".join(alpha)) if w]
    return own, msgs


def pooled(lp2, rng) -> None:
    """Test the neighbour alternation of 3301 pooled English against shuffles."""
    own, msgs = english_3301()
    x = np.array(own + msgs, float)
    null = np.array([bj.lag1(rng.permutation(x)) for _ in range(SHUFFLES)])
    obs = bj.lag1(x)
    p = float(np.mean(np.abs(null - null.mean()) >= abs(obs - null.mean())))
    y = np.array([w for r in lp2 for w in r], float)
    se = np.hypot(null.std(), 1 / np.sqrt(len(y)))
    print(f"BO2 3301's pooled English words {len(x)} ({len(own)} LP1, {len(msgs)} messages): lag-1 {obs:+.3f}")
    gap = (bj.lag1(y) - obs) / se
    print(f"   shuffle sd {null.std():.3f}; p {p:.4f}; LP2 {bj.lag1(y):+.3f}, {gap:+.1f} pooled SE away")


def sentences() -> list[list[list[int]]]:
    """Return Pride and Prejudice's sentences as rune words."""
    out = []
    for s in re.split(r"[.!?]", e6.body("pg1342.txt")):
        ws = [w for w in e6.words(text=s) if w]
        if ws:
            out.append(ws)
    return out


def cost(rng) -> None:
    """Print how far a per-sentence word scramble lowers the trigram score."""
    sents = sentences()
    rows = {}
    for name, scramble in (("as written", False), ("scrambled per sentence", True)):
        flat = []
        for ws in sents:
            order = rng.permutation(len(ws)) if scramble else range(len(ws))
            flat += [r for j in order for r in ws[j]]
        arr = np.array(flat[: len(flat) // WINDOW * WINDOW]).reshape(-1, WINDOW)
        sc = search.PLAIN_MODEL.score_batch(arr)
        rows[name] = float(np.mean(sc >= HIT))
        print(f"BO3 {name}: windows {len(sc)}; mean {sc.mean():.3f}; share at {HIT} or better {rows[name]:.3f}")
    hidden = rows["as written"] >= POWER and rows["scrambled per sentence"] < 0.5
    print(f"   a scramble hides a right key {hidden}")


def main() -> None:
    """Run the signature, alternation and scramble-cost tests."""
    rng = np.random.default_rng(3301)
    lp2, eng = bj.runs(segs=lp.UNSOLVED), bj.english()
    print(f"python {sys.version.split()[0]}; samples {SAMPLES}")
    function_words(lp2=lp2, eng=eng, rng=rng)
    pooled(lp2=lp2, rng=rng)
    cost(rng=rng)


if __name__ == "__main__":
    main()
