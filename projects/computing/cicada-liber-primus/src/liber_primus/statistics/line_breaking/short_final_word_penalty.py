"""Roadmap #041: TeX's demerits with a penalty on short line-final words and with a narrower measure that lets lines
overrun, fitted on alternate paragraphs and held out on the rest, and state in the doublet survival step.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.short_final_word_penalty
"""

import sys
from collections.abc import Callable
from functools import partial

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3

STRETCH = 50
SHORT = (1, 2, 3)
PENALTIES = (1e3, 1e4, 1e5, 1e6)
CUTS = (20, 40, 80, 160)
OVERRUN = (1, 100, 1e4)
MARGIN = 0.03
PERMUTATIONS = 10_000


def wrap(w: np.ndarray, size: np.ndarray, space: float, hard: float, cost: Callable[[float, int], float]) -> set[int]:
    """Return the break positions minimising the summed line cost over lines up to hard px, the last line free."""
    n = len(w)
    best, back = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            span = w[i:j].sum() + space * (j - i - 1)
            if span > hard:
                break
            c = best[i] + (0.0 if j == n else cost(span, int(size[j - 1])))
            if c < best[j]:
                best[j], back[j] = c, i
    cuts, j = set(), n
    while j:
        j = back[j]
        if j:
            cuts.add(int(j))
    return cuts


def short(span: float, last: int, limit: float, w: int, p: float) -> float:
    """Return the TeX demerits with a penalty on a short line-final word."""
    return ag3.tex(slack=limit - span, stretch=STRETCH) + (p if last <= w else 0.0)


def narrow(span: float, last: int, measure: float, o: float) -> float:
    """Return the TeX demerits with a narrower measure that lets lines overrun."""
    over = span - measure
    return ag3.tex(slack=max(-over, 0.0), stretch=STRETCH) + (o * over**2 if over > 0 else 0.0)


def share(
    ps: list, ss: list[set[int]], gw: np.ndarray, space: float, hard: float, cost: Callable
) -> tuple[float, float]:
    """Return the share of scored breaks reproduced, and the miss rate before words narrower than the median."""
    rows = []
    for p, keep in zip(ps, ss, strict=True):
        w = np.array([gw[[lp.IDX[c] for c in wd]].sum() for ln in p for wd in ln])
        size = np.array([len(wd) for ln in p for wd in ln])
        got = wrap(w=w, size=size, space=space, hard=hard, cost=cost)
        rows += [(b in got, w[b]) for b in keep]
    hit, width = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    return float(hit.mean()), float(np.mean(~hit[width <= np.median(width)]))


def breaks(gw: np.ndarray, space: float) -> None:
    """Fit both penalties on alternate paragraphs and hold out the rest."""
    paras, scored, _ = ag3.runs(join=False)
    limit = max(gw[[lp.IDX[c] for c in "".join(x)]].sum() + space * (len(x) - 1) for p in paras for x in p)
    fit, held = ([(paras[i], scored[i]) for i in range(h, len(paras), 2)] for h in (0, 1))
    halves = [([p for p, _ in x], [s for _, s in x]) for x in (fit, held)]
    base = partial(short, limit=limit, w=0, p=0.0)
    b = share(*halves[1], gw=gw, space=space, hard=limit, cost=base)
    print(
        f"baseline TeX stretch {STRETCH} at {limit:.0f} px: held out {b[0]:.3f}; misses before narrow words {b[1]:.3f}"
    )
    for name, grid in (
        (
            "AT1 short-word penalty",
            [(f"w {w}, P {p:.0e}", partial(short, limit=limit, w=w, p=p)) for w in SHORT for p in PENALTIES],
        ),
        (
            "AT2 narrower measure",
            [(f"-{c} px, O {o:.0e}", partial(narrow, measure=limit - c, o=o)) for c in CUTS for o in OVERRUN],
        ),
    ):
        scores = [(share(*halves[0], gw=gw, space=space, hard=limit, cost=c)[0], label, c) for label, c in grid]
        a, label, c = max(scores, key=lambda x: x[0])
        h = share(*halves[1], gw=gw, space=space, hard=limit, cost=c)
        print(f"{name}: best fit {label} ({a:.3f}); held out {h[0]:.3f}; misses before narrow words {h[1]:.3f}")
        print(f"   gain {h[0] - b[0]:+.3f}; helps {h[0] - b[0] >= MARGIN}")


def state(rng) -> None:
    """Test the doublet survival step for state in the rune differences."""
    segs = lp.segments()
    streams = [s for s in ([r for w in segs[i][0] for r in w] for i in lp.UNSOLVED) if len(s) > 50]
    runes = np.array([s[j] for s in streams for j in range(len(s) - 1) if s[j] == s[j + 1]])
    diff = np.diff(runes) % lp.N
    obs = np.bincount(diff, minlength=lp.N).max()
    null, equal = np.empty(PERMUTATIONS, int), np.empty(PERMUTATIONS)
    for t in range(PERMUTATIONS):
        d = np.diff(rng.permutation(runes)) % lp.N
        null[t], equal[t] = np.bincount(d, minlength=lp.N).max(), np.mean(d == 0)
    p = float(np.mean(null >= obs))
    print(
        f"AT3 survivors {len(runes)}; largest count of one difference {obs} (difference {np.bincount(diff).argmax()})"
    )
    print(f"   permutation mean {null.mean():.2f}, p {p:.4f}; state {p < 0.01}")
    print(f"   equal consecutive runes {np.mean(diff == 0):.3f}; permutation mean {equal.mean():.3f}")


def main() -> None:
    """Run the break fits and the doublet state test."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    print(f"python {sys.version.split()[0]}; permutations {PERMUTATIONS}")
    breaks(gw=gw, space=space)
    state(rng=rng)


if __name__ == "__main__":
    main()
