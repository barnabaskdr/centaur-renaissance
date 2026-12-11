"""Roadmap #002.3: the page-15 square's Fibonacci spiral as a skip schedule. If interrupters (unenciphered F) sat at
Fibonacci positions, cipher F would be near-certain there; the F share at those positions is compared with the
overall share, counted 0- and 1-based from each unsolved segment's start and each page's start.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.grid_and_square_ciphers.fibonacci_spiral_skip
"""

import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.page_level import page_restart_depth as pagedepth


def main():
    """Compare the F share at Fibonacci positions with the overall share per segment and page."""
    segs = lp.segments()
    streams = [np.array([r for w in segs[i][0] for r in w]) for i in lp.UNSOLVED]
    pages = [r for _, r in pagedepth.pages()]
    fib = [1, 2]
    while fib[-1] < 4000:
        fib.append(fib[-1] + fib[-2])
    print(f"python {sys.version.split()[0]}; F (rune 0) share at Fibonacci positions {fib[:8]}...")
    for label, units in (("segment", streams), ("page", pages)):
        allr = np.concatenate(units)
        for base in (0, 1):
            pos = np.array([s[f - base] for s in units for f in fib if 0 <= f - base < len(s)])
            print(
                f"  from {label} start, {base}-based: {int((pos == lp.F).sum())}/{len(pos)} = "
                f"{float(np.mean(pos == lp.F)):.4f}; overall F share {float(np.mean(allr == lp.F)):.4f}"
            )


if __name__ == "__main__":
    sys.exit(main())
