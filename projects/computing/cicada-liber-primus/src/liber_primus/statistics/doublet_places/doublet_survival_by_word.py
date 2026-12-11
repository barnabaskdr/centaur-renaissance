"""Round #298: doublet survival per checked pair against word length, the junction pair counted with the next word, on
segments 7–15, beside a flat skip-rule null and a one-redraw-per-word plant, both on the real word layout.
Usage: lab.py run cicada-liber-primus liber_primus.statistics.doublet_places.doublet_survival_by_word
"""

import itertools
import sys

import numpy as np

from liber_primus.core import gematria as lp

SIMS, CAP, Q = 2000, 12, 0.99


def layout() -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """Return the words, word-length positions and doublet indicators of the unsolved pairs."""
    words, lens, dbl = [], [], []
    for i in lp.UNSOLVED:
        prev = None
        for w in lp.segments()[i][0]:
            seq = ([prev] if prev is not None else []) + list(w)
            d = [int(a == b) for a, b in itertools.pairwise(seq)]
            lens += [min(len(w), CAP)] * len(d)
            dbl += d
            words.append([len(w), int(prev is not None)])
            prev = w[-1]
    return words, np.array(lens, dtype=float), np.array(dbl, dtype=float)


def slope(x: np.ndarray, y: np.ndarray) -> float:
    """Return the least-squares slope of y on x."""
    xc = x - x.mean()
    return float(xc @ (y - y.mean()) / (xc @ xc))


def redraw(words: list[list[int]], rng: np.random.Generator) -> np.ndarray:
    """Return doublet indicators from a plant that redraws once per word."""
    out, prev = [], None
    for n, joined in words:
        if not joined:
            prev = None
        w = rng.integers(0, lp.N, size=n)
        seq = np.r_[[prev], w] if prev is not None else w
        if (seq[1:] == seq[:-1]).any():
            w = rng.integers(0, lp.N, size=n)
            seq = np.r_[[prev], w] if prev is not None else w
        out += (seq[1:] == seq[:-1]).astype(float).tolist()
        prev = int(w[-1])
    return np.array(out)


def main() -> None:
    """Compare the real survival slope with the skip-rule null and the one-redraw plants."""
    rng = np.random.default_rng(298)
    words, x, y = layout()
    real = slope(x=x, y=y)
    null = np.array([slope(x=x, y=(rng.random(len(x)) < y.mean()).astype(float)) for _ in range(SIMS)])
    plants = [redraw(words=words, rng=rng) for _ in range(SIMS)]
    pslope = np.array([slope(x=x, y=p) for p in plants])
    pcount = np.array([p.sum() for p in plants])
    line = float(np.quantile(null, Q))
    power = float((pslope > line).mean())
    lo, hi = np.quantile(pcount, [0.01, 0.99])
    print(f"python {sys.version.split()[0]}; checked pairs {len(x)}; doublets {int(y.sum())}; rate {y.mean():.5f}")
    for a, b in ((1, 2), (3, 4), (5, 6), (7, 9), (10, CAP)):
        m = (x >= a) & (x <= b)
        print(f"   words of {a}-{b} runes: pairs {int(m.sum())}, doublets {int(y[m].sum())}, rate {y[m].mean():.5f}")
    print(f"#298 gate: {power:.3f} of redraw plants above the null line {line:.6f}; passes {power >= 0.8}")
    print(
        f"#298 real slope {real:.6f} against null line {line:.6f} (redraw plant median {np.median(pslope):.6f}); above {real > line}"
    )
    print(
        f"#298 count: real {int(y.sum())}, redraw plants 1st-99th {lo:.0f}-{hi:.0f}; excluded on count {not lo <= y.sum() <= hi}"
    )


if __name__ == "__main__":
    main()
