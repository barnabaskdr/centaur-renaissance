"""Round #374: whether every doublet touches a prime position, as random fillers at prime positions after a
doublet-free stage would force, counting positions from 0 or 1 over the whole text, each segment, page or line.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_avoidance_rules.prime_filler_positions
"""

import os
import sys

import numpy as np
from scipy.stats import binom

from liber_primus.core import gematria as lp
from liber_primus.statistics.doublet_avoidance_rules.doublets_at_prime_sums import _S, TEXTS, units


def positions(segs: list, *, counter: str, base: int) -> np.ndarray:
    """Position of each adjacent pair's second rune under a counter that restarts at each unit."""
    out, at = [], base
    for c, seen in segs:
        u = seen[counter] if counter != "text" else [0] * len(c)
        if counter != "text":
            at = base
        for j in range(len(c)):
            if j and u[j] != u[j - 1]:
                at = base
            if j:
                out.append(at)
            at += 1
    return np.array(out)


def touched(segs: list, counter: str, base: int) -> np.ndarray:
    """Return, per adjacent pair, whether it touches a prime position under the counter and base."""
    pos = positions(segs, counter=counter, base=base)
    return _S[pos] | _S[np.maximum(pos - 1, 0)]


def same(segs: list, counter: str) -> np.ndarray:
    """Doublets, leaving out a pair a restart splits, since that pair's two positions do not follow."""
    out = []
    for c, seen in segs:
        u = seen[counter] if counter != "text" else [0] * len(c)
        out += [c[j] == c[j + 1] and u[j] == u[j + 1] for j in range(len(c) - 1)]
    return np.array(out)


def table(segs: list) -> list[tuple]:
    """Return hit counts and p values for every counter and base form."""
    rows = []
    for counter in ("text", "segment", "page", "line"):
        for base in (0, 1):
            t, d = touched(segs, counter, base), same(segs, counter)
            hit, n, p0 = int(t[d].sum()), int(d.sum()), float(t.mean())
            rows.append((binom.sf(hit - 1, n, p0), counter, base, hit, n, p0))
    return rows


def plant(rng: np.random.Generator, segs: list, counter: str, base: int) -> list:
    """Each position under the counter is a filler if prime, else a draw avoiding the last non-filler rune."""
    out = []
    at = base
    for c, seen in segs:
        u = seen[counter] if counter != "text" else [0] * len(c)
        if counter != "text":
            at = base
        fake, last = [], -1
        for j in range(len(c)):
            if j and u[j] != u[j - 1]:
                at = base
            x = int(rng.integers(lp.N))
            if not _S[at]:
                while x == last:
                    x = int(rng.integers(lp.N))
                last = x
            fake.append(x)
            at += 1
        out.append((fake, seen))
    return out


def main() -> None:
    """Plant prime-position fillers as a control, then run the table on the unsolved segments."""
    rng = np.random.default_rng(374)
    segs = [units(TEXTS[i]) for i in lp.UNSOLVED]
    print(f"python {sys.version.split()[0]}; forms 8", flush=True)
    r = next(x for x in table(plant(rng, segs, "line", 1)) if x[1:3] == ("line", 1))
    print(
        f"control, line counter from 1: {r[3]} of {r[4]} doublets touch a prime position, base {r[5]:.3f}", flush=True
    )
    if os.environ.get("CONTROLS_ONLY"):
        return
    rows = sorted(table(segs))
    print(f"#374 highest share {max(x[3] / x[4] for x in rows):.3f}", flush=True)
    for p, counter, base, hit, n, p0 in rows:
        print(
            f"   p {p:.4f} (Bonferroni {min(1, p * 8):.3f}) {counter} from {base}: {hit} of {n}, base {p0:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
