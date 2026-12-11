"""Roadmap #102: fit #101's per-segment lines and copy-maximum midpoints to a + b / sqrt(within-word differences), and
test each segment's leave-one-out prediction against a 0.010 tolerance.
Usage: lab.py run cicada-liber-primus liber_primus.keysearch.scoring_floors.line_law_fit
"""

import re

import numpy as np

from liber_primus.core import gematria as lp
from liber_primus.keysearch.per_word_shift import whole_segment_word_shift as r100

TOLERANCE = 0.010
SOURCE = lp.RESULTS / "keysearch" / "r101_segment_lines_2026-10-31.out"
ROW = re.compile(r"segment (\d+): copy maxima (-[\d.]+) to (-[\d.]+), line (-[\d.]+)")


def loo(x: np.ndarray, *, y: np.ndarray) -> np.ndarray:
    """Return each point's leave-one-out prediction error under a least-squares line."""
    err = np.empty(len(x))
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        b, a = np.polyfit(x[keep], y[keep], deg=1)
        err[i] = a + b * x[i] - y[i]
    return err


def main() -> None:
    """Fit the line and midpoint laws and print each segment's leave-one-out error."""
    segs = lp.segments()
    rows = [tuple(map(float, m.groups())) for m in ROW.finditer(SOURCE.read_text())]
    seg = [int(r[0]) for r in rows]
    diffs = np.array([len(r100.whole(words=segs[i][0])[0]) - len(segs[i][0]) for i in seg])
    x = 1 / np.sqrt(diffs)
    for label, y in (
        ("line", np.array([r[3] for r in rows])),
        ("midpoint", np.array([(r[1] + r[2]) / 2 for r in rows])),
    ):
        b, a = np.polyfit(x, y, deg=1)
        err = loo(x=x, y=y)
        print(f"{label}: a {a:.4f}, b {b:.4f}; residual sd {np.std(a + b * x - y):.4f}")
        for i, d, v, e in zip(seg, diffs, y, err, strict=True):
            print(f"   segment {i}: differences {d}, value {v:.3f}, leave-one-out error {e:+.4f}")
        print(f"   max |error| {np.abs(err).max():.4f}; law holds: {bool(np.abs(err).max() < TOLERANCE)}")


if __name__ == "__main__":
    main()
