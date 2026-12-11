"""Roadmap #022.4: how the unsolved pages' lines were broken. Runes, separators and their sum per line, their
correlation, and a regression of runes on separators, against a fixed character count and a fixed width in points.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.line_breaking.line_structure
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

SEPARATORS = "-.;&'\""
ENDS = ".&§"  # a line ending a sentence or paragraph is not full width


def lines() -> list[tuple[int, int]]:
    """Return the rune and separator counts of every unsolved-page line."""
    out = []
    for s, page in t3.pages():
        if s not in lp.UNSOLVED:
            continue
        ls = [re.sub(rf"[^{lp.RUNES}{re.escape(SEPARATORS)}]", "", x) for x in page.split("/")]
        ls = [x for x in ls if any(c in lp.IDX for c in x)]
        for x in ls[:-1]:
            if x[-1] not in ENDS:
                out.append((sum(c in lp.IDX for c in x), sum(c in SEPARATORS for c in x)))
    return out


def main() -> None:
    """Print the correlation and regression of runes on separators per line."""
    a = np.array(lines())
    r, s = a[:, 0], a[:, 1]
    total = r + s
    slope, icept = np.polyfit(s, r, 1)
    resid = r - (slope * s + icept)
    print(f"python {sys.version.split()[0]}; full-width unsolved lines {len(a)}")
    print(f"AA4 runes per line: mean {r.mean():.2f}, sd {r.std():.2f}, range {r.min()}-{r.max()}")
    print(f"   separators per line: mean {s.mean():.2f}, sd {s.std():.2f}")
    print(f"   runes + separators: mean {total.mean():.2f}, sd {total.std():.2f} (fixed count at sd < 1.5)")
    print(f"   correlation runes, separators {np.corrcoef(r, s)[0, 1]:+.3f} (fixed width predicts negative)")
    print(
        f"   regression runes = {icept:.2f} {slope:+.3f} × separators; residual sd {resid.std():.2f} "
        f"(fixed width at < 1 rune); a separator is {-slope:.2f} runes wide"
    )
    vals, counts = np.unique(total, return_counts=True)
    print(
        "   commonest runes + separators:",
        ", ".join(f"{v}×{c}" for v, c in sorted(zip(vals, counts, strict=False), key=lambda x: -x[1])[:6]),
    )


if __name__ == "__main__":
    main()
