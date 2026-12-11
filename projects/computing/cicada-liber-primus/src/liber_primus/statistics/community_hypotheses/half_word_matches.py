"""Round #383: a word whose two halves share a key chunk makes c_i = c_(i+h) exactly where the plaintext matches at lag
h = ⌈L/2⌉, so within-word matches at that lag beat the rune-shuffled rate; 10-11 rune words held out.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.community_hypotheses.half_word_matches
"""

import os
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.alphabet_and_transposition.retranscribed_texts import spell

DRAWS, PLANTS, LENGTH = 5000, 10, 12_956
GROUPS = {"6-9 runes": range(6, 10), "12+ runes": range(12, 99), "10-11 runes, held out": range(10, 12)}


def lagged(words: list[list[int]], *, lengths: range) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the runes and the two index arrays of each same-word pair at lag ⌈L/2⌉."""
    flat, a, b = [], [], []
    for w in words:
        at, n = len(flat), len(w)
        flat += w
        if n in lengths:
            h = (n + 1) // 2
            a += [at + i for i in range(n - h)]
            b += [at + i + h for i in range(n - h)]
    return np.array(flat), np.array(a), np.array(b)


def test(words: list[list[int]], lengths: range, rng: np.random.Generator, draws: int) -> tuple[int, int, float]:
    """Return observed matches at the half-word lag, the pair count and a shuffle p value."""
    x, a, b = lagged(words, lengths=lengths)
    seen = int((x[a] == x[b]).sum())
    null = np.array([(y[a] == y[b]).sum() for y in (rng.permutation(x) for _ in range(draws))])
    return seen, len(a), float((np.sum(null >= seen) + 1) / (draws + 1))


def plant(words: list[list[int]], rng: np.random.Generator) -> list[list[int]]:
    """Return the words enciphered with a key whose two halves share one chunk."""
    out = []
    for w in words:
        h = (len(w) + 1) // 2
        k = rng.integers(0, lp.N, h)
        out.append([(r + int(k[i % h])) % lp.N for i, r in enumerate(w)])
    return out


def main() -> None:
    """Run planted controls, then test the held-out 10 to 11 rune words for half-word matches."""
    rng = np.random.default_rng(383)
    text = spell((lp.RAW / "keytexts" / "liber_aleph.txt").read_text(encoding="utf-8", errors="ignore"), spelling="cw")
    print(f"python {sys.version.split()[0]}; draws {DRAWS}", flush=True)
    hits = dict.fromkeys(GROUPS, 0)
    for _ in range(PLANTS):
        start = int(rng.integers(0, len(text) - 4000))
        window = [w for w in text[start : start + 4000] if w]
        fake = plant(window, rng)
        for g, lengths in GROUPS.items():
            hits[g] += test(fake, lengths, rng, 500)[2] < 0.01
    print(f"control, plants with p under 0.01: {hits}", flush=True)
    if os.environ.get("CONTROLS_ONLY"):
        return
    words = [w for i in lp.UNSOLVED for w in lp.segments()[i][0] if w]
    for g, lengths in GROUPS.items():
        seen, n, p = test(words, lengths, rng, DRAWS)
        print(f"#383 {g}: {seen} of {n} = {seen / max(n, 1):.4f}; shuffle p {p:.4f}", flush=True)


if __name__ == "__main__":
    main()
