"""Round #542: an excess of 8-rune words, as base32 groups spelt in runes would give. R = n8 / sqrt(n7 n9) against
English lengthened by L + Binomial(L, 0.095); plants replace a share of words by 8-rune tokens. Stages: gate, real.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.eight_rune_excess
"""

import os

import numpy as np

from liber_primus.bounds.additive_keys.rarest_step_bound import english
from liber_primus.core import gematria as lp
from liber_primus.statistics.language_word_lengths import language_length_atlas as r520
from liber_primus.statistics.shared_machinery.page_alignment_battery import rules_clean

Q, BLOCKS, PLANTS, SIZE = 0.095, 1000, 200, 2928


def bump(lengths: np.ndarray) -> float:
    """Return R = n8 / sqrt(n7 n9) of a word-length array."""
    n = np.bincount(lengths, minlength=10)
    return float(n[8] / np.sqrt(n[7] * n[9]))


def blocks(base: np.ndarray, count: int, rng: np.random.Generator, token: float = 0.0) -> np.ndarray:
    """Draw lengthened English blocks, optionally replacing a share of words by 8-rune tokens."""
    out = []
    for _ in range(count):
        s = int(rng.integers(0, len(base) - SIZE))
        b = base[s : s + SIZE]
        b = b + rng.binomial(b, Q)
        if token:
            b = np.where(rng.random(SIZE) < token, 8, b)
        out.append(bump(b))
    return np.array(out)


def main() -> None:
    """Run the STAGE env stage: gate or real."""
    rng = np.random.default_rng(542)
    bases = {
        "Pride and Prejudice": np.array([len(w) for w in english()]),
        "Burton": np.array(r520.held(*r520.HELD["Early modern English (Burton)"])),
    }
    lines = {k: float(np.quantile(blocks(v, BLOCKS, rng), 0.995)) for k, v in bases.items()}
    print("lines", {k: round(v, 3) for k, v in lines.items()}, flush=True)
    top = max(lines.values())
    power = {}
    for share in (0.02, 0.01):
        p = blocks(bases["Pride and Prejudice"], PLANTS, rng, share)
        power[share] = float((p > top).mean())
        print(f"plants at {share}: mean R {p.mean():.3f}, power {power[share]:.2f}", flush=True)
    if os.environ["STAGE"] == "real" and power[0.02] >= 0.8:
        rules_clean("542")
        segs = lp.segments()
        lp2 = np.array([len(w) for i in lp.UNSOLVED for w in segs[i][0]])
        r = bump(lp2)
        print(f"LP2 R {r:.3f} against line {top:.3f}: {'over' if r > top else 'under'}", flush=True)


if __name__ == "__main__":
    main()
