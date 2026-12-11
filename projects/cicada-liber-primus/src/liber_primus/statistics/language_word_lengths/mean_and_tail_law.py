"""Round #543: can a lengthening law give LP2's mean word length (4.42) and its short upper tail together? Binomial per
rune and one per word, fitted to the mean on three bases; N12 and the maximum against LP2's. Stage: real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.mean_and_tail_law
"""

import os

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.language_word_lengths import language_length_atlas as r520
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

MEAN, SIZE, BLOCKS, PLANTS, ALPHA = 4.42, 2928, 2000, 200, 0.005


def block(base: np.ndarray, rng: np.random.Generator, resample: bool) -> np.ndarray:
    """Draw one block of word lengths from a base text, resampled or contiguous."""
    if resample:
        return rng.choice(base, SIZE)
    s = int(rng.integers(0, len(base) - SIZE))
    return base[s : s + SIZE]


def lengthen(b: np.ndarray, *, law: str, m: float, rng: np.random.Generator) -> np.ndarray:
    """Lengthen a block by a binomial per rune or one rune per word to LP2 mean."""
    if law == "binomial":
        return b + rng.binomial(b, MEAN / m - 1)
    if law == "one per word":
        return b + (rng.random(len(b)) < MEAN - m)
    return b


def stats(b: np.ndarray) -> tuple[int, int]:
    """Return the count of words of 12 or more runes and the maximum length."""
    return int((b >= 12).sum()), int(b.max())


def main() -> None:
    """Compare each lengthening law with LP2 mean, N12 and maximum on three bases."""
    rules_clean("543")
    segs = lp.segments()
    lp2 = np.array([len(w) for i in lp.UNSOLVED for w in segs[i][0]])
    n12, mx = stats(lp2)
    print(f"LP2: mean {lp2.mean():.3f}, N12 {n12}, max {mx}", flush=True)
    bases = {
        "Pride and Prejudice": (np.array([len(w) for w in english()]), False),
        "Burton": (np.array(r520.held(*r520.HELD["Early modern English (Burton)"])), False),
        "solved pages": (np.array([len(w) for ws in lp.plain_segments() for w in ws]), True),
    }
    rng = np.random.default_rng(543)
    lines = {}
    for name, (base, rs) in bases.items():
        m = float(base.mean())
        for law in ("binomial", "one per word", "as written"):
            if law != "as written" and not 0 < MEAN - m <= (1 if law == "one per word" else m):
                continue
            s = np.array([stats(lengthen(block(base, rng, rs), law=law, m=m, rng=rng)) for _ in range(BLOCKS)])
            p12, pmx = float((s[:, 0] <= n12).mean()), float((s[:, 1] <= mx).mean())
            lines[(name, law)] = float(np.quantile(s[:, 0], ALPHA))
            verdict = "excluded" if min(p12, pmx) < ALPHA else "stands"
            print(
                f"{name} (mean {m:.2f}), {law}: N12 median {np.median(s[:, 0]):.0f}, P(<= {n12}) {p12:.4f}; "
                f"max median {np.median(s[:, 1]):.0f}, P(<= {mx}) {pmx:.4f}: {verdict}",
                flush=True,
            )
    base, _ = bases["Pride and Prejudice"]
    m = float(base.mean())
    plants = np.array(
        [stats(lengthen(block(base, rng, False), law="one per word", m=m, rng=rng))[0] for _ in range(PLANTS)]
    )
    line = lines[("Pride and Prejudice", "binomial")]
    print(f"power: one-per-word blocks under the binomial N12 line {line:.0f}: {(plants < line).mean():.2f}")


if __name__ == "__main__":
    if os.environ["STAGE"] == "real":
        main()
