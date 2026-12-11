"""Roadmap #071: the searches' trigram score on Pride and Prejudice with function words removed at random rates, and
#070.3's five word-layer statistics on every local English text as written.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.trimmed_text_scores
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import cipher_family_search as search
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods import runs_between_periods as bj
from liber_primus.statistics.word_length_english import function_word_removal as bw

WINDOW = 200
HIT = -4.50
RATES = (0.0, 0.25, 0.5, 0.75, 1.0)
HIDES = 0.5
CLEAR = 0.8
SAMPLES = 200
SENTENCES = 168
NOT_ENGLISH = ("Caesar (Latin)", "Beowulf (Old English)")


def scorer(rng) -> None:
    """Print the trigram score of English windows with function words removed at rate f."""
    toks = re.findall(r"[A-Za-z]+", e6.body("pg1342.txt"))
    print(f"BX2 trigram score of 200-rune windows with function words removed at rate f; hit line {HIT}:")
    shares = {}
    for f in RATES:
        keep = [t for t in toks if t.upper() not in bw.FUNCTION or rng.random() >= f]
        flat = np.array([r for w in e6.words(text=" ".join(keep)) for r in w])
        sc = search.PLAIN_MODEL.score_batch(flat[: len(flat) // WINDOW * WINDOW].reshape(-1, WINDOW))
        shares[f] = float(np.mean(sc >= HIT))
        print(f"   f {f:.2f}: windows {len(sc)}; mean {sc.mean():.3f}; share at the line {shares[f]:.3f}")
    low = min(shares.values())
    print(f"   trimmed English hides a right key {low < HIDES}; lead leaves the searches untouched {low >= CLEAR}")


def registers(rng) -> None:
    """Print whether the five LP2 word-layer values fall inside each English text range."""
    real = bw.stats(bj.runs(segs=lp.UNSOLVED))
    raw = {**k1.raw_texts(), "Pride and Prejudice": e6.body("pg1342.txt")}
    print("BX3 LP2's five word-layer values inside each English text's sample ranges:")
    full = []
    for name, text in raw.items():
        if name in NOT_ENGLISH:
            continue
        sents = [ws for ws in ([len(w) for w in e6.words(text=s) if w] for s in re.split(r"[.!?]", text)) if ws]
        if len(sents) < SENTENCES:
            continue
        sims = np.array(
            [bw.stats([sents[i] for i in rng.choice(len(sents), SENTENCES, replace=False)]) for _ in range(SAMPLES)]
        )
        lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
        ok = (lo <= real) & (real <= hi)
        full += [name] if ok.all() else []
        inside = ", ".join(n for n, k in zip(bw.NAMES, ok, strict=True) if k) or "none"
        print(f"   {name}: {int(ok.sum())} of 5 ({inside})")
    print(f"   texts matching all five {full or 'none'}")


def main() -> None:
    """Run the scorer and the register tests."""
    rng = np.random.default_rng(3301)
    print(f"python {sys.version.split()[0]}")
    scorer(rng=rng)
    registers(rng=rng)


if __name__ == "__main__":
    main()
