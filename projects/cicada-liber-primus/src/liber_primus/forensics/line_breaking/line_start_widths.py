"""Roadmap #029: a width-matched null for the line-start excess (#029.1), whether line-final words are narrow (#029.2),
and whether even and odd pages were set to different measures (#029.3).
Usage: lab.py run cicada-liber-primus liber_primus.forensics.line_breaking.line_start_widths
"""

import re
import sys

import numpy as np
from scipy.stats import ks_2samp

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.statistics.line_start_excess import line_key_reset as af2
from liber_primus.statistics.line_start_excess import line_opening_words as ag1
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

NULLS = 10_000
DECILES = 10
SPACE = 17.0
KS_P = 0.01
GAP_PX = 20


def ink(w: list[int], gw: np.ndarray) -> float:
    """Return the summed glyph width of a rune word."""
    return float(gw[w].sum())


def ah1(gw: np.ndarray, *, rng: np.random.Generator) -> None:
    """Compare the line-start rune IoC with nulls matched on word ink width."""
    opening, rest = ag1.words()
    obs = af2.ioc(np.array([[w[0] for w in opening]]))[0]
    edges = np.quantile([ink(w=w, gw=gw) for w in opening + rest], np.linspace(0, 1, DECILES + 1)[1:-1])
    bins = np.digitize([ink(w=w, gw=gw) for w in rest], edges)
    pool = {b: np.array([w[0] for w, k in zip(rest, bins, strict=True) if k == b]) for b in range(DECILES)}
    want = np.digitize([ink(w=w, gw=gw) for w in opening], edges)
    draws = np.empty((NULLS, len(opening)), int)
    for b in np.unique(want):
        cols = np.flatnonzero(want == b)
        draws[:, cols] = pool[b][rng.integers(len(pool[b]), size=(NULLS, len(cols)))]
    null = af2.ioc(draws)
    line = float(np.percentile(null, 99))
    print(
        f"AH1 opening first-rune IoC {obs:.3f}; width-matched null mean {null.mean():.3f}, 99th percentile {line:.3f}"
    )
    print(f"   excess is layout {obs <= line}")


def ah2(gw: np.ndarray, *, rng: np.random.Generator) -> None:
    """Test whether line-final words are narrower than other words."""
    final, other = [], []
    for s, page in t3.pages():
        if s not in lp.UNSOLVED:
            continue
        for x in [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", y) for y in page.split("/")]:
            ws = [[lp.IDX[c] for c in w] for w in re.split(rf"[{re.escape(aa4.SEPARATORS)}]", x) if w]
            if not ws:
                continue
            if x[-1] not in aa4.ENDS and x[-1] not in aa4.SEPARATORS:
                final.append(ink(w=ws[-1], gw=gw))
                other += [ink(w=w, gw=gw) for w in ws[:-1]]
            else:
                other += [ink(w=w, gw=gw) for w in ws]
    other_a = np.array(other)
    null = other_a[rng.integers(len(other_a), size=(NULLS, len(final)))].mean(axis=1)
    lo, hi = np.percentile(null, [1, 99])
    verdict = "narrow" if np.mean(final) < lo else "wide" if np.mean(final) > hi else "neither"
    print(
        f"AH2 line-final words {len(final)}: mean ink {np.mean(final):.1f} px; null {null.mean():.1f} ({lo:.1f}-{hi:.1f})"
    )
    print(f"   line-final words are {verdict}")


def ah3(gw: np.ndarray) -> None:
    """Compare line widths on even and odd pages."""
    widths: dict[int, list[float]] = {0: [], 1: []}
    for n, (s, page) in enumerate(t3.pages()):
        if s not in lp.UNSOLVED:
            continue
        for x in [re.sub(rf"[^{lp.RUNES}{re.escape(aa4.SEPARATORS)}]", "", y) for y in page.split("/")]:
            if any(c in lp.IDX for c in x) and x[-1] not in aa4.ENDS:
                runes = [lp.IDX[c] for c in x if c in lp.IDX]
                widths[n % 2].append(ink(w=runes, gw=gw) + SPACE * sum(c in aa4.SEPARATORS for c in x))
    even, odd = np.array(widths[0]), np.array(widths[1])
    p = ks_2samp(even, odd).pvalue
    gap = abs(np.median(even) - np.median(odd))
    two = p < KS_P and gap > GAP_PX
    print(
        f"AH3 full lines on even pages {len(even)}, odd {len(odd)}: medians {np.median(even):.0f} and {np.median(odd):.0f} px"
    )
    print(f"   Kolmogorov-Smirnov p {p:.3g}; median gap {gap:.0f} px; two measures {two}")


def main() -> None:
    """Run the line-start, line-final and even-odd width tests."""
    rng = np.random.default_rng(3301)
    gw = ae2.widths()
    print(f"python {sys.version.split()[0]}; nulls {NULLS}; separator {SPACE:.0f} px")
    ah1(gw=gw, rng=rng)
    ah2(gw=gw, rng=rng)
    ah3(gw=gw)


if __name__ == "__main__":
    main()
