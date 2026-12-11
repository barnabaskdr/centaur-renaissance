"""Roadmap #031: whether segments 7-11 and 12-15 were set differently (line widths, #027.3's break shares at the widest
line overall), and each of segments 12-15's opening first-rune IoC beside its width-matched null, descriptively.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.line_breaking.segment_halves_measure
"""

import re
import sys

import numpy as np
from scipy.stats import ks_2samp

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.line_start_excess import line_start_location as ai1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

SPACE = 17.0
KS_P = 0.01
GAP_PX = 20
SHARE_GAP = 0.10


def pages(segments: range) -> list[list[str]]:
    """Return the lines of each page in the given segments, keeping runes and separators only."""
    out = []
    for s, page in t3.pages():
        if s in segments:
            ls = [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", x) for x in page.split("/")]
            out.append([x for x in ls if any(c in lp.IDX for c in x)])
    return out


def ink(line: list[str], gw: np.ndarray) -> float:
    """Return the width of a line of rune words including separators."""
    return float(gw[[lp.IDX[c] for c in "".join(line)]].sum() + SPACE * (len(line) - 1))


def shares(paras: list[list[list[str]]], gw: np.ndarray, limit: float) -> tuple[float, float]:
    """Return the greedy and balanced shares of inner breaks reproduced."""
    hits, total = [0, 0], 0
    for p in paras:
        w = np.array([gw[[lp.IDX[c] for c in word]].sum() for line in p for word in line])
        observed = set(np.cumsum([len(line) for line in p])[:-1].tolist())
        total += len(observed)
        hits[0] += len(observed & af3.greedy(w=w, space=SPACE, limit=limit))
        hits[1] += len(observed & af3.optimal(w=w, space=SPACE, limit=limit))
    return hits[0] / total, hits[1] / total


def main() -> None:
    """Compare line widths and break shares of the two segment halves and the opening IoC nulls."""
    gw = ae2.widths()
    paras = {name: af3.paragraphs(pages=pages(segments=segs)) for name, segs in ai1.HALVES.items()}
    limit = max(ink(line=x, gw=gw) for ps in paras.values() for p in ps for x in p)
    full = {
        name: np.array(
            [
                ink(line=re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x), gw=gw)
                for ls in pages(segs)
                for x in ls
                if x[-1] not in aa4.ENDS
            ]
        )
        for name, segs in ai1.HALVES.items()
    }
    a, b = full.values()
    p = ks_2samp(a, b).pvalue
    gap = abs(np.median(a) - np.median(b))
    print(f"python {sys.version.split()[0]}; separator {SPACE:.0f} px; limit {limit:.0f} px (widest line overall)")
    print(
        f"AJ1 full-line ink medians {' and '.join(f'{n} {np.median(v):.0f} px ({len(v)})' for n, v in full.items())}; "
        f"KS p {p:.3g}; gap {gap:.0f} px; width change {p < KS_P and gap > GAP_PX}"
    )
    sh = {name: shares(paras=ps, gw=gw, limit=limit) for name, ps in paras.items()}
    for name, (g, o) in sh.items():
        print(f"   {name}: breaks reproduced greedy {g:.3f}, balanced {o:.3f}")
    (_, o1), (_, o2) = sh.values()
    print(f"   breaking change {abs(o1 - o2) >= SHARE_GAP}")
    rng = np.random.default_rng(3301)
    opening, rest = ai1.words()
    edges = np.quantile([gw[w].sum() for w, _, _ in opening] + [gw[w].sum() for w in rest], np.linspace(0, 1, 11)[1:-1])
    firsts = np.array([w[0] for w in rest])
    print("AJ2 per segment, descriptive:")
    for s in ai1.HALVES["12-15"]:
        want = [w for w, _, seg in opening if seg == s]
        obs = af2.ioc(np.array([[w[0] for w in want]]))[0]
        null = af2.ioc(firsts[ai1.matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)])
        print(
            f"   segment {s}: words {len(want)}; IoC {obs:.3f}; null mean {null.mean():.3f}, 95th {np.percentile(null, 95):.3f}"
        )


if __name__ == "__main__":
    main()
