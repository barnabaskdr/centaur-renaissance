"""Round #239: the unsolved word lengths scored by multinomial log-likelihood under #008.2's 14 source texts spelt in
runes three ways: greedy digraphs (markerrune), TH and NG only, and letter by letter.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.language_word_lengths.spelling_variant_likelihood
"""

import re
import sys

import numpy as np

from liber_primus.bounds.additive_keys.marker_rune import runes
from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines import outside_key_sources as k1

BINS, MARGIN = 12, float(np.log(100))
SPARE = ("ING", "TH", "NG")


def spare(word: str) -> int:
    """Return the rune count of a word spelt with only TH and NG digraphs."""
    n, i = 0, 0
    while i < len(word):
        i += next((len(d) for d in SPARE if word.startswith(d, i)), 1)
        n += 1
    return n


def hist(lengths: list[int]) -> np.ndarray:
    """Return the word-length histogram capped at the last bin."""
    return np.bincount(np.minimum(lengths, BINS), minlength=BINS + 1)[1:]


def main() -> None:
    """Score the unsolved lengths under the three spellings of the source texts."""
    ws = [w for t in k1.raw_texts().values() for w in re.findall(r"[A-Z]+", t.upper())]
    unsolved = hist(lengths=[len(w) for i in lp.UNSOLVED for w in lp.segments()[i][0]])
    solved = [len(w) for s in lp.plain_segments() for w in s]
    conv = {
        "greedy digraphs": [len(runes(w)) for w in ws],
        "TH and NG only": [spare(word=w) for w in ws],
        "letter by letter": [len(w) for w in ws],
    }
    print(f"python {sys.version.split()[0]}; source words {len(ws)}; unsolved words {unsolved.sum()}")
    mean_u = float((np.arange(1, BINS + 1) * unsolved).sum() / unsolved.sum())
    print(f"   unsolved mean length {mean_u:.3f} (12+ binned as 12); solved plaintext mean {np.mean(solved):.3f}")
    ll = {}
    for name, ls in conv.items():
        h = hist(lengths=ls)
        p = (h + 0.5) / (h + 0.5).sum()
        ll[name] = float((unsolved * np.log(p)).sum())
        print(f"   {name}: mean {np.mean(ls):.3f}; log-likelihood {ll[name]:.1f}")
    best = max(ll, key=lambda k: ll[k])
    lead = min(ll[best] - v for k, v in ll.items() if k != best)
    print(f"best {best}, lead {lead:.1f} over the next; fits best by the margin: {lead > MARGIN}")


if __name__ == "__main__":
    main()
