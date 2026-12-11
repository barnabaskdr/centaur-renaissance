"""Roadmap #028.1: whether #027.2's line-start excess comes from which words open lines, against first runes of words
of the same rune count that do not open a line, with each rune's excess set beside its glyph width.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.line_opening_words
"""

import re
import sys

import numpy as np
from scipy.stats import spearmanr

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.statistics.line_start_excess import line_key_reset as af2

NULLS = 10_000
LEVEL = 99


def words() -> tuple[list[list[int]], list[list[int]]]:
    """Return the opening words of #027.2's full lines and every word that does not open a line."""
    opening, rest = [], []
    for ls in af1.pages():
        for x in ls:
            ws = [[lp.IDX[c] for c in w] for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            full = x[-1] not in aa4.ENDS and sum(len(w) for w in ws) > max(af2.POSITIONS)
            starts_word = x[0] not in aa4.SEPARATORS
            if full and starts_word:
                opening.append(ws[0])
                rest += ws[1:]
            else:
                rest += ws
    return opening, rest


def main() -> None:
    """Compare opening-word first runes with width-matched non-opening words and glyph widths."""
    rng = np.random.default_rng(3301)
    opening, rest = words()
    obs = af2.ioc(np.array([[w[0] for w in opening]]))[0]
    firsts: dict[int, list[int]] = {}
    for w in rest:
        firsts.setdefault(min(len(w), 8), []).append(w[0])
    pool = {k: np.array(v) for k, v in firsts.items()}
    lengths = np.array([min(len(w), 8) for w in opening])
    draws = np.empty((NULLS, len(opening)), int)
    for k in np.unique(lengths):
        cols = np.flatnonzero(lengths == k)
        draws[:, cols] = pool[k][rng.integers(len(pool[k]), size=(NULLS, len(cols)))]
    null = af2.ioc(draws)
    line = float(np.percentile(null, LEVEL))
    print(
        f"python {sys.version.split()[0]}; opening words {len(opening)}; other words {len(rest)}; lengths capped at 8"
    )
    print(
        f"AG1 opening first-rune IoC {obs:.3f}; length-matched null mean {null.mean():.3f}, 99th percentile {line:.3f}"
    )
    print(f"   excess unexplained by word length {obs > line}")
    gw = ae2.widths()
    at = np.bincount([w[0] for w in opening], minlength=lp.N) / len(opening)
    base = np.bincount([w[0] for w in rest], minlength=lp.N) / len(rest)
    ratio = at / np.maximum(base, 1e-9)
    rho, p = spearmanr(ratio, gw)
    print(
        f"   descriptive: Spearman of each rune's opening share over its share elsewhere with glyph width {rho:+.3f} (p {p:.3f})"
    )
    for r in np.argsort(-ratio)[:3]:
        print(
            f"   descriptive: {lp.LATIN[r]} opens {at[r]:.3f} of lines against {base[r]:.3f} of other words; width {gw[r]:.0f} px"
        )


if __name__ == "__main__":
    main()
