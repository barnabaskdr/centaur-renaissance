"""Roadmap #032: segment 15's line-start excess per page (descriptive) and whether its doublet share and rune IoC
differ from random 15-page sets of the unsolved pages.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.last_segment_line_starts
"""

import re
import sys

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.line_start_excess import line_start_location as ai1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

SEGMENT = 15
NULLS = 10_000
TAILS = (0.25, 99.75)


def stats(pages: list[np.ndarray]) -> tuple[float, float]:
    """Return the doublet share of adjacent pairs inside pages and the rune IoC × 29."""
    pairs = sum(len(p) - 1 for p in pages)
    doublets = sum(int((p[1:] == p[:-1]).sum()) for p in pages)
    return doublets / pairs, lp.ioc(np.concatenate(pages))


def main() -> None:
    """Print segment 15 line-start excess per page and compare doublets and IoC with random page sets."""
    rng = np.random.default_rng(3301)
    gw = ae2.widths()
    unsolved = [(n, s, page) for n, (s, page) in enumerate(t3.pages()) if s in lp.UNSOLVED]
    runes = [np.array([lp.IDX[c] for c in page if c in lp.IDX]) for _, _, page in unsolved]
    seg = [r for r, (_, s, _) in zip(runes, unsolved, strict=True) if s == SEGMENT]
    print(f"python {sys.version.split()[0]}; unsolved pages {len(unsolved)}; segment {SEGMENT} pages {len(seg)}")
    obs = stats(seg)
    null = np.array(
        [stats([runes[i] for i in rng.choice(len(runes), size=len(seg), replace=False)]) for _ in range(NULLS)]
    )
    for k, name in enumerate(("doublet share", "rune IoC")):
        lo, hi = np.percentile(null[:, k], TAILS)
        print(
            f"AK2 {name}: segment {obs[k]:.4f}; null mean {null[:, k].mean():.4f} ({lo:.4f}-{hi:.4f}); differs {not lo <= obs[k] <= hi}"
        )
    opening, rest = ai1.words()
    edges = np.quantile([gw[w].sum() for w, _, _ in opening] + [gw[w].sum() for w in rest], np.linspace(0, 1, 11)[1:-1])
    firsts = np.array([w[0] for w in rest])
    pages15 = [(n, page) for n, s, page in unsolved if s == SEGMENT]
    print("AK1 per page of segment 15, descriptive (page index in transcription order; the last two are pages 54-55):")
    for k, (n, page) in enumerate(pages15):
        ls = [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", x) for x in page.split("/")]
        ls = [x for x in ls if any(c in lp.IDX for c in x)]
        want = []
        for x in ls:
            ws = [[lp.IDX[c] for c in w] for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            if x[-1] not in aa4.ENDS and sum(map(len, ws)) > max(af2.POSITIONS) and x[0] not in aa4.SEPARATORS:
                want.append(ws[0])
        if len(want) < 2:
            print(f"   page {n}: opening words {len(want)}")
            continue
        o = af2.ioc(np.array([[w[0] for w in want]]))[0]
        nl = af2.ioc(firsts[ai1.matched(want=want, rest=rest, edges=edges, gw=gw, rng=rng)])
        mark = " (54-55)" if k >= len(pages15) - 2 else ""
        print(
            f"   page {n}{mark}: opening words {len(want)}; IoC {o:.3f}; null mean {nl.mean():.3f}, 95th {np.percentile(nl, 95):.3f}"
        )


if __name__ == "__main__":
    main()
