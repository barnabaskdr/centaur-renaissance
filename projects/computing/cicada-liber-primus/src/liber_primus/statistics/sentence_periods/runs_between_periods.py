"""Roadmap #057: LP2's runs between periods against random placement, word length by position within a run, whether
line-ending periods sit on short lines, and the lag-1 correlation of consecutive word lengths.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.sentence_periods.runs_between_periods
"""

import re
import sys

import numpy as np
from scipy.stats import fisher_exact, kruskal, ks_2samp

from liber_primus.bounds.additive_keys import rarest_step_bound as e6
from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3
from liber_primus.statistics.sentence_periods import doublets_at_sentence_ends as be
from liber_primus.statistics.sentence_periods import word_length_at_periods as bh

GEOMETRIC = 100_000
SHUFFLES = 1_000
MIN_RUN = 5
SHORT = 0.9
SPACE = 17
ALPHA = 0.01
NAMES = ("first", "early", "middle", "late", "last")


def english() -> list[list[int]]:
    """Return Pride and Prejudice's sentences as lists of rune word lengths."""
    out = []
    for s in re.split(r"[.!?]", e6.body("pg1342.txt")):
        ws = [len(w) for w in e6.words(text=s) if w]
        if ws:
            out.append(ws)
    return out


def runs(segs) -> list[list[int]]:
    """Return each period-bounded run of a set of segments as its word lengths."""
    out = []
    texts = be.texts()
    for i in segs:
        cur = []
        for w, _, end in bh.words(seg=texts[i]):
            cur.append(len(w))
            if end:
                out.append(cur)
                cur = []
    return out


def placement(lp2, *, lp1, eng, rng) -> None:
    """Test the LP2 runs between periods against geometric, LP1 and English runs."""
    n2 = np.array([len(r) for r in lp2])
    geo = rng.geometric(p=1 / n2.mean(), size=GEOMETRIC)
    pg, p1, pe = (ks_2samp(n2, x).pvalue for x in (geo, [len(r) for r in lp1], [len(r) for r in eng]))
    print(f"BJ1 LP2 runs {len(n2)}, mean {n2.mean():.1f}; KS p against geometric {pg:.4f}, LP1 {p1:.4f}, P&P {pe:.2g}")
    print(f"   random placement {pg >= 0.05 and pe < ALPHA}")


def profile(lp2, *, lp1, eng) -> None:
    """Print the mean word length by position within a run."""
    print(f"BJ2 mean word length by position (runs of {MIN_RUN}+ words):")
    for name, rs in (("LP2", lp2), ("LP1", lp1), ("P&P", eng)):
        bins: list[list[int]] = [[] for _ in NAMES]
        for r in rs:
            if len(r) < MIN_RUN:
                continue
            bins[0].append(r[0])
            bins[4].append(r[-1])
            mid = r[1:-1]
            for j, x in enumerate(mid):
                bins[1 + 3 * j // len(mid)].append(x)
        means = ", ".join(f"{a} {np.mean(b):.2f}" for a, b in zip(NAMES, bins, strict=True))
        p = float(kruskal(*bins).pvalue)
        peak = NAMES[int(np.argmax([np.mean(b) for b in bins]))]
        print(f"   {name}: {means}; Kruskal-Wallis p {p:.2g}; peak {peak}")
        if name == "LP2":
            print(f"   LP2 flat {p >= ALPHA}")


def lines() -> None:
    """Test whether line-ending periods sit on short lines."""
    gw = ae2.widths()
    rows = []
    for s, page in t3.pages():
        if s not in lp.UNSOLVED:
            continue
        ls = [re.sub(r"[^" + lp.RUNES + r"\-.;&'\"]", "", x) for x in page.split("/")]
        ls = [x for x in ls if any(c in lp.IDX for c in x)]
        width = [gw[[lp.IDX[c] for c in x if c in lp.IDX]].sum() + SPACE * sum(c not in lp.IDX for c in x) for x in ls]
        top = max(width)
        rows += [(x[-1], w < SHORT * top) for x, w in zip(ls[:-1], width[:-1], strict=True)]
    share = {}
    for label, f in (
        ("period", lambda c: c == "."),
        ("separator", lambda c: c == "-"),
        ("rune", lambda c: c in lp.IDX),
    ):
        sel = [short for end, short in rows if f(end)]
        share[label] = float(np.mean(sel))
        print(f"BJ3 lines ending in a {label}: {len(sel)}; short {share[label]:.3f}")
    print(f"   paragraph ends explain the tie {share['period'] >= 0.8 and share['separator'] < 0.2}")
    full = [end for end, short in rows if not short]
    dot = sum(e == "." for e in full)
    sep = sum(e == "-" for e in full)
    texts = be.texts()
    dots = sum(texts[i].count(".") for i in lp.UNSOLVED)
    seps = sum(texts[i].count("-") for i in lp.UNSOLVED)
    p = float(fisher_exact([[dot, dots - dot], [sep, seps - sep]], alternative="greater").pvalue)
    print(f"   full-width lines: periods at the line end {dot}/{dots}, separators {sep}/{seps}; p {p:.4f}")


def lag1(x: np.ndarray) -> float:
    """Return the lag-1 correlation of a series."""
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def alternation(lp2, *, lp1, eng, rng) -> None:
    """Test the lag-1 correlation of consecutive word lengths against shuffles."""
    flat = {k: np.array([w for r in rs for w in r], float) for k, rs in (("LP2", lp2), ("LP1", lp1), ("P&P", eng))}
    null = np.array([lag1(rng.permutation(flat["LP2"])) for _ in range(SHUFFLES)])
    obs, ref = lag1(flat["LP2"]), lag1(flat["P&P"])
    p = float(np.mean(np.abs(null - null.mean()) >= abs(obs - null.mean())))
    print(f"BJ4 lag-1 word-length correlation: LP2 {obs:+.3f}, LP1 {lag1(flat['LP1']):+.3f}, P&P {ref:+.3f}")
    print(f"   LP2 shuffle null mean {null.mean():+.3f} (sd {null.std():.3f}); two-sided p {p:.4f}")
    print(f"   LP2 keeps word-order structure {p < ALPHA and np.sign(obs - null.mean()) == np.sign(ref)}")


def main() -> None:
    """Run the placement, profile, line and alternation tests."""
    rng = np.random.default_rng(3301)
    lp2, lp1, eng = runs(segs=lp.UNSOLVED), runs(segs=bh.LP1), english()
    print(f"python {sys.version.split()[0]}; runs LP2 {len(lp2)}, LP1 {len(lp1)}, P&P {len(eng)}")
    placement(lp2=lp2, lp1=lp1, eng=eng, rng=rng)
    profile(lp2=lp2, lp1=lp1, eng=eng)
    lines()
    alternation(lp2=lp2, lp1=lp1, eng=eng, rng=rng)


if __name__ == "__main__":
    main()
