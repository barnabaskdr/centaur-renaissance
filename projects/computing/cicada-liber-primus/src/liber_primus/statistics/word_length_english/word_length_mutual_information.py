"""Round #303: lag-1 mutual information of consecutive word lengths (capped at 12) as a z against within-segment
word-order shuffles, on segments 7–15, against rune-spelt English runs and letter-to-length code plants.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.word_length_english.word_length_mutual_information
"""

import re
import sys
from collections import Counter

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1
from liber_primus.statistics.sentence_periods.unit_start_word_length import PROSE

CAP, SHUFFLES, RUNS, PLANTS = 12, 2000, 10, 10


def mi(x: np.ndarray, y: np.ndarray) -> float:
    """Return the mutual information of paired word lengths in bits."""
    t = np.bincount(x * (CAP + 1) + y, minlength=(CAP + 1) ** 2).reshape(CAP + 1, CAP + 1) / len(x)
    px, py = t.sum(1), t.sum(0)
    m = t > 0
    return float((t[m] * np.log2(t[m] / np.outer(px, py)[m])).sum())


def z(segs: list[np.ndarray], rng: np.random.Generator) -> float:
    """Return the z of the lag-1 mutual information against within-segment shuffles."""

    def stat(ss: list[np.ndarray]) -> float:
        return mi(np.concatenate([s[:-1] for s in ss]), np.concatenate([s[1:] for s in ss]))

    null = [stat([rng.permutation(s) for s in segs]) for _ in range(SHUFFLES)]
    return (stat(segs) - float(np.mean(null))) / float(np.std(null))


def english(text: str) -> np.ndarray:
    """Return the capped word lengths of a text spelt in runes."""
    return np.minimum([len(runes(w)) for w in re.findall(r"[A-Z]+", text.upper())], CAP)


def main() -> None:
    """Test the unsolved segments against English runs and letter-to-length plants."""
    rng = np.random.default_rng(303)
    segs = [np.minimum([len(w) for w in lp.segments()[i][0]], CAP) for i in lp.UNSOLVED]
    total = sum(map(len, segs))
    real = z(segs=segs, rng=rng)
    raw = k1.raw_texts()
    refs = []
    for name in PROSE:
        ls = english(text=raw[name])
        for r in range(RUNS):
            if (r + 1) * total <= len(ls):
                refs.append((z(segs=[ls[r * total : (r + 1) * total]], rng=rng), f"{name} run {r}"))
    solved = np.minimum([len(w) for ws in lp.plain_segments() for w in ws], CAP)
    refs.append((z(segs=[solved], rng=rng), "solved Liber Primus"))
    rmax = max(refs)
    freq = [L for L, _ in Counter(np.concatenate(segs).tolist()).most_common()]
    letters = re.sub(r"[^A-Z]", "", raw["Matthew (KJV)"].upper())
    code = {ch: freq[i % len(freq)] for i, (ch, _) in enumerate(Counter(letters).most_common())}
    step = (len(letters) - total) // PLANTS
    plants = [
        z(segs=[np.array([code[c] for c in letters[p * step : p * step + total]])], rng=rng) for p in range(PLANTS)
    ]
    print(f"python {sys.version.split()[0]}; unsolved words {total}; English runs {len(refs)}")
    print(f"   English z: max {rmax[0]:.2f} ({rmax[1]}), median {np.median([r[0] for r in refs]):.2f}")
    print(f"   plants z: {' '.join(f'{p:.1f}' for p in plants)}")
    passed = sum(p > rmax[0] for p in plants)
    print(f"#303 gate: {passed} of {PLANTS} plants above the English maximum; passes {passed >= 8}")
    print(f"#303 real z {real:.2f} against English maximum {rmax[0]:.2f}; above {real > rmax[0]}")


if __name__ == "__main__":
    main()
