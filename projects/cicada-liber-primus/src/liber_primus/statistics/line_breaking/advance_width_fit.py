"""Roadmap #043: whether pages differ in how well TeX's rewrap fits under advance widths, a proportional advance model,
and the word space refitted with bearings.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_breaking.advance_width_fit
"""

import sys
from functools import partial

import numpy as np
from scipy.stats import spearmanr

from liber_primus.forensics.line_breaking import pixel_or_count_breaks as ae2
from liber_primus.forensics.line_breaking import separator_width_fit as af1
from liber_primus.forensics.line_breaking import tex_demerit_wrap as ag3
from liber_primus.statistics.line_breaking import side_bearing_widths as au

STRETCH = 50
BEARING = 15
PERMUTATIONS = 10_000
ALPHA = 0.01
SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
BEARINGS = (0, 5, 10, 15, 20, 25, 30)
SPACES = range(5, 41)
NEED = 0.02
NEAR = 0.01
SHARP = 5


def hits(paras: list, scored: list[set[int]], gw, space: float, c: float) -> np.ndarray:
    """Return each paragraph's (hits, misses) under TeX's rewrap, at one measure: the widest line of all paragraphs."""
    limit = max(au.widths(p=[x], gw=gw, c=c).sum() + space * (len(x) - 1) for p in paras for x in p)
    out = []
    for p, keep in zip(paras, scored, strict=True):
        got = ag3.wrap(w=au.widths(p=p, gw=gw, c=c), space=space, limit=limit, cost=partial(ag3.tex, stretch=STRETCH))
        h = len(keep & got)
        out.append((h, len(keep) - h))
    return np.array(out)


def chi(counts: np.ndarray, page: np.ndarray) -> float:
    """Return the chi-square of page-by-column hit counts against their margins."""
    pages = np.unique(page)
    obs = np.array([counts[page == k].sum(axis=0) for k in pages])
    obs = obs[obs.sum(axis=1) > 0]
    exp = obs.sum(axis=1, keepdims=True) * obs.sum(axis=0) / obs.sum()
    return float(((obs - exp) ** 2 / exp).sum())


def pages(paras: list, scored: list[set[int]], gw, space: float, rng) -> None:
    """Test whether pages differ in rewrap fit under each bearing by permutation."""
    page = np.array(au.starts())
    for c in (0, BEARING):
        counts = hits(paras=paras, scored=scored, gw=gw, space=space, c=c)
        obs = chi(counts=counts, page=page)
        null = np.array([chi(counts=counts[rng.permutation(len(counts))], page=page) for _ in range(PERMUTATIONS)])
        p = float(np.mean(null >= obs))
        has = counts.sum(axis=1) > 0
        rho, rp = spearmanr(
            [len(x) for x, h in zip(paras, has, strict=True) if h], counts[has, 0] / counts[has].sum(axis=1)
        )
        share = {k: counts[page == k, 0].sum() / max(counts[page == k].sum(), 1) for k in np.unique(page)}
        worst = sorted((v, k) for k, v in share.items() if counts[page == k].sum() >= 10)[:3]
        print(
            f"   bearing {c} px: reproduced {counts[:, 0].sum() / counts.sum():.3f}; length rho {rho:.3f}, p {rp:.4f}"
        )
        print(
            f"      page chi-square {obs:.1f}; permutation mean {null.mean():.1f}, p {p:.4f}; pages differ {p < ALPHA}"
        )
        print("      lowest pages with 10+ breaks (index, share): " + ", ".join(f"{k} {v:.2f}" for v, k in worst))


def share(paras: list, scored: list[set[int]], gw, space: float, c: float) -> float:
    """Return the share of line breaks the rewrap reproduces."""
    counts = hits(paras=paras, scored=scored, gw=gw, space=space, c=c)
    return float(counts[:, 0].sum() / counts.sum())


def scale(paras: list, scored: list[set[int]], gw, space: float) -> None:
    """Fit the advance scale and bearing on even paragraphs and hold out the odd."""
    even, odd = ([paras[i] for i in range(h, len(paras), 2)] for h in (0, 1))
    se, so = ([scored[i] for i in range(h, len(paras), 2)] for h in (0, 1))
    fits = [(share(paras=even, scored=se, gw=gw * a, space=space, c=c), a, c) for a in SCALES for c in BEARINGS]
    f, a, c = max(fits)
    held = share(paras=odd, scored=so, gw=gw * a, space=space, c=c)
    base = share(paras=odd, scored=so, gw=gw, space=space, c=BEARING)
    print(f"AV2 best fit a {a}, c {c} ({f:.3f}); held out {held:.3f} against a 1, c {BEARING}: {base:.3f}")
    print(f"   gain {held - base:+.3f}; proportional term needed {held - base >= NEED}")


def spaces(paras: list, *, scored: list[set[int]], gw) -> None:
    """Print the best word separator and bearing and the span of near-best values."""
    grid = {(s, c): share(paras=paras, scored=scored, gw=gw, space=s, c=c) for s in SPACES for c in BEARINGS}
    (s, c), top = max(grid.items(), key=lambda x: x[1])
    near = [x for x in SPACES if max(grid[(x, b)] for b in BEARINGS) >= top - NEAR]
    span = max(near) - min(near)
    print(f"AV3 best separator {s} px with bearing {c} px: {top:.3f}")
    print(
        f"   separators within {NEAR} of the top: {min(near)}-{max(near)} px ({len(near)} values); sharp {span <= SHARP}"
    )
    for b in BEARINGS:
        best = max(SPACES, key=lambda x: grid[(x, b)])
        print(f"   bearing {b} px: best separator {best} px, {grid[(best, b)]:.3f}")


def main() -> None:
    """Run AV1 to AV3: page differences, advance scale and word space."""
    rng = np.random.default_rng(3301)
    gw, space = ae2.widths(), af1.fit()
    paras, scored, _ = ag3.runs(join=False)
    print(f"python {sys.version.split()[0]}; paragraphs {len(paras)}; permutations {PERMUTATIONS}")
    print("AV1 pages, at one measure for all paragraphs (bearing 0 corrects AU3, which measured each paragraph alone):")
    pages(paras=paras, scored=scored, gw=gw, space=space, rng=rng)
    scale(paras=paras, scored=scored, gw=gw, space=space)
    spaces(paras=paras, scored=scored, gw=gw)


if __name__ == "__main__":
    main()
