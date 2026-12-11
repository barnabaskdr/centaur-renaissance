"""Round #269: the unsolved runes grouped by word length and position in the word, each group's IoC as a z against rune
shuffles over the same layout, the largest z against its shuffle line, with a length-and-position table plant.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.grid_and_geometry.word_length_position_ioc
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

CAP, MIN, SHUFFLES, Q = 12, 40, 1000, 0.99


def groups(words: list[list[int]]) -> np.ndarray:
    """Label each rune by its word length and its position in the word."""
    return np.array([min(len(w), CAP) * CAP + j for w in words for j in range(min(len(w), CAP))])


def iocs(flat: np.ndarray, g: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Return the IoC of each group that holds enough runes."""
    counts = np.zeros((CAP * CAP + CAP, lp.N))
    np.add.at(counts, (g, flat), 1)
    n = counts.sum(axis=1)[keep]
    c = counts[keep]
    return (c * (c - 1)).sum(axis=1) / (n * (n - 1)) * lp.N


def test(words: list[list[int]], rng: np.random.Generator) -> tuple[float, float, int]:
    """Return the largest IoC z against rune shuffles over the same layout."""
    words = [w[:CAP] if len(w) > CAP else w for w in words]
    flat, g = np.array([r for w in words for r in w]), groups(words)
    keep = np.flatnonzero(np.bincount(g, minlength=CAP * CAP + CAP) >= MIN)
    null = np.array([iocs(flat=rng.permutation(flat), g=g, keep=keep) for _ in range(SHUFFLES)])
    mu, sd = null.mean(axis=0), null.std(axis=0)
    real = float(((iocs(flat=flat, g=g, keep=keep) - mu) / sd).max())
    return real, float(np.quantile(((null - mu) / sd).max(axis=1), Q)), len(keep)


def main() -> None:
    """Test the unsolved runes and the length-and-position table plant."""
    rng = np.random.default_rng(269)
    u = [w for i in lp.UNSOLVED for w in lp.segments()[i][0]]
    text = next(iter(k1.raw_texts().values()))
    plain = [runes(w) for w in re.findall(r"[A-Z]+", text.upper())][: len(u)]
    table = rng.integers(0, lp.N, size=(CAP + 1, CAP))
    plant = [[(r + int(table[min(len(w), CAP), j])) % lp.N for j, r in enumerate(w[:CAP])] for w in plain]
    pz, pl, pk = test(words=plant, rng=rng)
    print(f"python {sys.version.split()[0]}; unsolved words {len(u)}; control words {len(plant)}", flush=True)
    print(f"   control: largest z {pz:+.2f} against line {pl:+.2f} over {pk} groups; passes {pz > pl}", flush=True)
    z, line, k = test(words=u, rng=rng)
    print(f"#269 length-and-position groups {k}: largest z {z:+.2f} against line {line:+.2f}; above {z > line}")


if __name__ == "__main__":
    main()
