"""Round #485: the Möbius map c = k/(p + s) needs no search. With k nonzero, cipher F can only be a rune sent to ∞ in
clear, so each s fixes F's share and the cipher IoC from the solved shares alone; this prints them for every s.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.cipher_family_models.mobius_map
"""

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.shared_engines.primorial_keystream import PLAIN


def main() -> None:
    """Print the cipher F share and expected IoC for every Möbius shift s from the solved shares."""
    sol = np.bincount(np.concatenate([np.array(x) for x in PLAIN]), minlength=lp.N) / sum(map(len, PLAIN))
    c = np.array([r for i in lp.UNSOLVED for w in lp.segments()[i][0] for r in w])
    print(f"runes {len(c)}; cipher F {int((c == 0).sum())}, share {(c == 0).mean():.4f}; solved F {sol[0]:.4f}")
    rows = []
    for s in range(lp.N):
        clear = -s % lp.N
        d = np.r_[0, np.full(lp.N - 1, (1 - sol[clear]) / (lp.N - 1))]
        d[clear] += sol[clear]
        rows.append((float(lp.N * d @ d), round(d[0] * len(c)), s, lp.LATIN[clear]))
    for ioc, f, s, name in sorted(rows):
        print(f"s {s} clear {name}: ioc {ioc:.4f}; expected cipher F {f}")


if __name__ == "__main__":
    main()
