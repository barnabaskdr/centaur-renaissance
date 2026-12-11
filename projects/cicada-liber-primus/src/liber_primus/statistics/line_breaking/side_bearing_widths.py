"""Roadmap #042: line breaking with a constant side-bearing per rune, whether balanced breaking makes line-final words
narrow, and whether TeX's rewrap fits some paragraphs or pages worse than others.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.side_bearing_widths
"""

import sys
from functools import partial

import numpy as np
from scipy.stats import chi2_contingency, spearmanr

from liber_primus.core import gematria as lp
from liber_primus.forensics.line_breaking import greedy_or_balanced_wrap as af3
from liber_primus.forensics.line_breaking import line_structure as aa4
from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3

STRETCH = 50
BEARINGS = (0, 5, 10, 15, 20, 25, 30)
MARGIN = 0.03
RESAMPLES = 10_000
MIN_BREAKS = 10
ALPHA = 0.01


def starts() -> list[int]:
    """Return the page index on which each of #028.3's page-cut paragraphs starts, in #028.3's order."""
    out, open_at = [], None
    for k, ls in enumerate(af1.pages()):
        if open_at is not None:
            out.append(open_at)
            open_at = None
        for x in ls:
            open_at = k if open_at is None else open_at
            if x[-1] in aa4.ENDS:
                out.append(open_at)
                open_at = None
    if open_at is not None:
        out.append(open_at)
    return out


def widths(p: list[list[str]], gw: np.ndarray, c: float) -> np.ndarray:
    """Return word widths from glyph widths plus a constant bearing per rune."""
    return np.array([gw[[lp.IDX[ch] for ch in wd]].sum() + c * len(wd) for ln in p for wd in ln])


def rows(ps: list, ss: list[set[int]], gw: np.ndarray, space: float, c: float) -> list[tuple[bool, float]]:
    """Return (reproduced, next word's ink width) for each scored break under TeX's rewrap with bearing c."""
    limit = max(widths(p=[x], gw=gw, c=c).sum() + space * (len(x) - 1) for p in ps for x in p)
    out = []
    for p, keep in zip(ps, ss, strict=True):
        got = ag3.wrap(w=widths(p=p, gw=gw, c=c), space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH))
        ink = widths(p=p, gw=gw, c=0)
        out += [(b in got, float(ink[b])) for b in keep]
    return out


def summary(r: list[tuple[bool, float]]) -> tuple[float, float]:
    """Return the hit share and the miss share on narrow words."""
    hit, w = np.array([x[0] for x in r]), np.array([x[1] for x in r])
    return float(hit.mean()), float(np.mean(~hit[w <= np.median(w)]))


def bearings(paras: list, *, scored: list[set[int]], gw: np.ndarray, space: float) -> None:
    """Fit the bearing on even paragraphs and hold out the odd."""
    halves = [
        ([paras[i] for i in range(h, len(paras), 2)], [scored[i] for i in range(h, len(paras), 2)]) for h in (0, 1)
    ]
    fits = [(summary(rows(*halves[0], gw=gw, space=space, c=c))[0], c) for c in BEARINGS]
    a, c = max(fits)
    base, best = (summary(rows(*halves[1], gw=gw, space=space, c=x)) for x in (0, c))
    print("AU1 fitting-half share by bearing: " + ", ".join(f"{x} px {s:.3f}" for s, x in fits))
    print(f"   c 0: held out {base[0]:.3f}, misses before narrow words {base[1]:.3f}")
    print(f"   best fit c {c} ({a:.3f}): held out {best[0]:.3f}, misses before narrow words {best[1]:.3f}")
    print(f"   gain {best[0] - base[0]:+.3f}; helps {best[0] - base[0] >= MARGIN}")


def finals(paras: list, gw: np.ndarray, space: float, rng) -> None:
    """Test whether balanced breaking makes line-final words narrow."""
    limit = max(widths(p=[x], gw=gw, c=0).sum() + space * (len(x) - 1) for p in paras for x in p)
    real, tex, greedy = [], [], []
    for p in paras:
        w = widths(p=p, gw=gw, c=0)
        real += [w[i - 1] for i in np.cumsum([len(ln) for ln in p])[:-1]]
        tex += [w[i - 1] for i in ag3.wrap(w=w, space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH))]
        greedy += [w[i - 1] for i in af3.greedy(w=w, space=space, limit=limit)]
    real = np.array(real)
    boot = real[rng.integers(len(real), size=(RESAMPLES, len(real)))].mean(axis=1)
    lo, hi = np.percentile(boot, (2.5, 97.5))
    print(f"AU2 line-final words: real mean {real.mean():.1f} px (95% {lo:.1f}-{hi:.1f}), lines {len(real)}")
    print(
        f"   TeX rewrap {np.mean(tex):.1f}; greedy {np.mean(greedy):.1f}; balanced breaking explains {lo <= np.mean(tex) <= hi}"
    )


def uneven(paras: list, *, scored: list[set[int]], gw: np.ndarray, space: float) -> None:
    """Test whether the rewrap fits some paragraphs or pages worse than others."""
    page = starts()
    if len(page) != len(paras):
        raise ValueError(f"{len(page)} start pages for {len(paras)} paragraphs")
    per = [summary(rows([p], [s], gw=gw, space=space, c=0)) if s else None for p, s in zip(paras, scored, strict=True)]
    lines = np.array([len(p) for p, x in zip(paras, per, strict=True) if x])
    share = np.array([x[0] for x in per if x])
    rho, p = spearmanr(lines, share)
    print(f"AU3 paragraphs with scored breaks {len(share)}; share against line count rho {rho:.3f}, p {p:.4f}")
    print(f"   length matters {p < ALPHA}")
    for h, label in ((0, "even"), (1, "odd")):
        print(f"   {label} half: mean lines {np.mean([len(x) for x in paras[h::2]]):.1f}")
    counts: dict[int, list[int]] = {}
    for k, pp, s in zip(page, paras, scored, strict=True):
        if s:
            r = rows([pp], [s], gw=gw, space=space, c=0)
            hits = sum(x[0] for x in r)
            counts.setdefault(k, [0, 0])
            counts[k][0] += hits
            counts[k][1] += len(r) - hits
    table = [v for v in counts.values() if sum(v) >= MIN_BREAKS]
    stat, p, *_ = chi2_contingency(table)
    worst = sorted(((v[0] / sum(v), k) for k, v in counts.items() if sum(v) >= MIN_BREAKS))[:3]
    print(
        f"   pages with {MIN_BREAKS}+ breaks {len(table)}; chi-square {stat:.1f}, p {p:.4f}; pages differ {p < ALPHA}"
    )
    print("   lowest pages (index, share): " + ", ".join(f"{k} {s:.2f}" for s, k in worst))


def main() -> None:
    """Run the bearing fit, final-word and unevenness tests."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras, scored, _ = ag3.runs(join=False)
    print(f"python {sys.version.split()[0]}; paragraphs {len(paras)}; separator {space:.0f} px")
    bearings(paras=paras, scored=scored, gw=gw, space=space)
    finals(paras=paras, gw=gw, space=space, rng=rng)
    uneven(paras=paras, scored=scored, gw=gw, space=space)


if __name__ == "__main__":
    main()
