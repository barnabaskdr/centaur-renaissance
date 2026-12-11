"""Confirmation test for the page-head excess, fixed before running: over within-segment page pairs, runes 0-49, the
LLR of English p1 - p2 differences against uniform on the 28 NON-ZERO aligned differences (the zero bin is
excluded). Null: page y shifted by d = 1..60; confirm only if the aligned value exceeds all 60.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.page_level.page_head_excess_confirmation
"""

import sys
from itertools import combinations

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.page_level.page_restart_depth import HEAD, pages

N = 29
SHIFTS = 60


def main():
    """Compute the non-zero-difference LLR at alignment and at each of 60 shifts and print the verdict."""
    flat = np.array([r for ws in lp.plain_segments() for w in ws for r in w])
    u = np.bincount(flat, minlength=N) / len(flat)
    d = np.array([sum(u[a] * u[(a - k) % N] for a in range(N)) for k in range(N)])
    llr = np.log(d[1:] / d[1:].sum() * 28)
    pairs = [(x, y) for (a, x), (b, y) in combinations(pages(), 2) if a == b]

    def stat(s):
        total, n = 0.0, 0
        for x, y in pairs:
            for u_, v in ((x, y), (y, x)) if s else ((x, y),):
                if len(v) >= HEAD + s:
                    diff = (u_[:HEAD] - v[s : s + HEAD]) % N
                    diff = diff[diff != 0]
                    total += float(llr[diff - 1].sum())
                    n += len(diff)
        return total / n * 10000

    obs = stat(0)
    null = np.array([stat(s) for s in range(1, SHIFTS + 1)])
    print(f"python {sys.version.split()[0]}; within-segment pairs {len(pairs)}; LLR per 10,000 non-zero differences")
    print(
        f"aligned {obs:+.2f}; shifted mean {null.mean():+.2f}, sd {null.std():.2f}, max {null.max():+.2f}; "
        f"rank {int(np.sum(null >= obs)) + 1} of {SHIFTS + 1}"
    )
    print("CONFIRMED" if obs > null.max() else "NOT CONFIRMED")


if __name__ == "__main__":
    sys.exit(main())
