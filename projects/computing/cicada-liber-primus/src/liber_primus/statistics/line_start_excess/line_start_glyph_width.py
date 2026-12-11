"""Round #007 follow-up: battery 1's line-start departure (#007.14a) against glyph width. Font rune classes have fixed
widths (#004.1), so wide runes may start lines more often. Reports IoC by line position, the width correlation and
the residue.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.line_start_excess.line_start_glyph_width
"""

import numpy as np
from scipy.stats import chi2, spearmanr

from liber_primus.core import gematria as lp
from liber_primus.statistics.shared_machinery import first_departure_battery as b

GLYPHS = lp.GLYPHS


def ioc(x: np.ndarray) -> float:
    """Return the index of coincidence of a rune array."""
    k = np.bincount(x, minlength=lp.N)
    return float(lp.N * (k * (k - 1)).sum() / (len(x) * (len(x) - 1)))


def widths() -> np.ndarray:
    """Median width/height of each rune class over #004.1's 12,651 agreeing glyphs; boxes are (y0, y1, x0, x1)."""
    d = np.load(GLYPHS)
    w = (d["box"][:, 3] - d["box"][:, 2]) / (d["box"][:, 1] - d["box"][:, 0])
    return np.round(np.array([np.median(w[d["y"] == r]) for r in range(lp.N)]), 2)


def main() -> None:
    """Report IoC by line position, the glyph-width correlation and the residue within width classes."""
    c, lay = b.unsolved()
    ls = lay.line_start
    starts = np.flatnonzero(ls)
    ends = np.r_[starts[1:], len(c)]
    print(f"lines {len(starts)}; starting mid-word {int((ls & ~lay.word_start).sum())}")
    print(
        "IoC × 29 by position in line:",
        " ".join(
            f"{p}:{ioc(np.array([c[s + p] for s, e in zip(starts, ends, strict=True) if e - s > p])):.3f}"
            for p in range(6)
        ),
        f"last:{ioc(c[ends - 1]):.3f}",
    )
    wid = widths()
    f = np.bincount(c[~ls], minlength=lp.N) / (~ls).sum()
    for name, m in (
        ("all line starts", ls),
        ("mid-word", ls & ~lay.word_start),
        ("at a word start", ls & lay.word_start),
    ):
        cnt = np.bincount(c[m], minlength=lp.N)
        rho, p = spearmanr(wid, np.log((cnt + 0.5) / (f * m.sum() + 0.5)))
        print(f"{name} ({int(m.sum())}): Spearman width vs excess over 29 runes rho {rho:.3f}, p {p:.2g}")
    rng = np.random.default_rng(3301)
    null = np.array([wid[rng.choice(c, size=ls.sum())].mean() for _ in range(10_000)])
    obs = wid[c[ls]].mean()
    print(
        f"mean width: all runes {wid[c].mean():.3f}, line starts {obs:.3f} (z {(obs - null.mean()) / null.std():.1f}), "
        f"line ends {wid[c[ends - 1]].mean():.3f}"
    )
    stat, df = 0.0, 0
    for cls in np.unique(wid):
        rs = np.flatnonzero(wid == cls)
        if len(rs) > 1:
            a = np.array([(c[ls] == r).sum() for r in rs])
            o = np.array([(c[~ls] == r).sum() for r in rs])
            stat += float(((a - a.sum() * o / o.sum()) ** 2 / (a.sum() * o / o.sum())).sum())
            df += len(rs) - 1
    print(f"within width classes: chi-square {stat:.1f} on df {df}, p {chi2.sf(stat, df):.2f}")


if __name__ == "__main__":
    main()
