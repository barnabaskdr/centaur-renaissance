"""Roadmap #015.7–#015.8: hidden channels in the drawn page. #015.7 splits each rune's #004.1 glyph images in two and
compares the split's separation with Gaussian noise of the same spread, and whether a split follows the page. #015.8
measures whether the gap between two runes, or a glyph's baseline, varies by more than a pixel, as bits would need.
Usage: lab.py run cicada-liber-primus liber_primus.forensics.provenance.glyph_channels
"""

import sys
from collections import defaultdict

import numpy as np

from liber_primus.core import gematria as lp

DIMS = 10
NOISE = 50
MIN_PAIR = 10


def two_means(x: np.ndarray, *, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    """Return the separation (centroid distance over pooled within-cluster sd) of the best of five 2-means runs."""
    best = (-1.0, np.zeros(len(x), int))
    for _ in range(5):
        c = x[rng.choice(len(x), 2, replace=False)]
        for _ in range(30):
            lab = ((x[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
            if lab.min() == lab.max():
                break
            c = np.array([x[lab == k].mean(0) for k in (0, 1)])
        if lab.min() == lab.max():
            continue
        within = np.sqrt(np.mean([((x[lab == k] - c[k]) ** 2).sum(1).mean() for k in (0, 1)]))
        sep = float(np.linalg.norm(c[0] - c[1]) / within)
        if sep > best[0]:
            best = (sep, lab)
    return best


def t7(x: np.ndarray, *, y: np.ndarray, page: np.ndarray, rng: np.random.Generator) -> None:
    """Compare each rune glyph 2-means split separation with Gaussian noise fits and with page."""
    print(f"T7: per rune, 2-means separation on the top {DIMS} principal components against {NOISE} Gaussian fits")
    for r in range(29):
        xr = x[y == r]
        if len(xr) < 40:
            continue
        xc = xr - xr.mean(0)
        _u, _s, vt = np.linalg.svd(xc, full_matrices=False)
        z = xc @ vt[:DIMS].T
        sep, lab = two_means(x=z, rng=rng)
        sd = z.std(0)
        null = [two_means(x=rng.normal(size=z.shape) * sd, rng=rng)[0] for _ in range(NOISE)]
        pages = sorted(set(page[y == r]))
        share = [lab[page[y == r] == p].mean() for p in pages]
        pure = np.mean([min(s_, 1 - s_) < 0.1 for s_ in share])
        flag = " TWO FORMS?" if sep > max(null) else ""
        print(
            f"   rune {r:2d} ({len(xr)} glyphs): separation {sep:.2f}, noise max {max(null):.2f}, "
            f"minor cluster {min(lab.mean(), 1 - lab.mean()):.2f}, pages one-sided {pure:.2f}{flag}"
        )


def t8(box: np.ndarray, *, y: np.ndarray, page: np.ndarray) -> None:
    """Measure whether inter-rune gaps and glyph baselines vary by more than a pixel."""
    pairs, base = defaultdict(list), []
    for i in range(len(box) - 1):
        same_line = page[i] == page[i + 1] and abs(int(box[i + 1, 0]) - int(box[i, 0])) < 25
        if same_line and box[i + 1, 2] > box[i, 3]:
            gap = int(box[i + 1, 2] - box[i, 3])
            if gap < 12:
                pairs[(int(y[i]), int(y[i + 1]))].append(gap)
            base.append(int(box[i + 1, 1]) - int(box[i, 1]))
    sds = np.array([np.std(v) for v in pairs.values() if len(v) >= MIN_PAIR])
    b = np.array(base)
    print(
        f"T8: {len(sds)} in-word rune pairs with ≥ {MIN_PAIR} instances; gap sd median {np.median(sds):.2f} px, "
        f"max {sds.max():.2f} px; consecutive baseline difference sd {b.std():.2f} px, |diff| > 2 px {np.mean(abs(b) > 2):.3f}"
    )


def main() -> None:
    """Run the glyph split test and the gap and baseline test."""
    d = np.load(lp.GLYPHS)
    print(f"python {sys.version.split()[0]}; glyphs {len(d['y'])}; pages {len(set(d['page']))}")
    t7(x=d["X"].astype(float), y=d["y"], page=d["page"], rng=np.random.default_rng(3301))
    t8(box=d["box"], y=d["y"], page=d["page"])


if __name__ == "__main__":
    main()
