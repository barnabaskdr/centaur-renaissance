"""#004.1 check: nearest cleaned class centroid on the position-labelled glyph crops; disagreements are segmentation
slips, font variants or candidate transcription errors, and are listed for inspection.
Usage: lab.py run cicada-liber-primus liber_primus.transcription.glyph_consistency
"""

import sys
from collections import Counter

import numpy as np

from liber_primus.core import gematria as lp


def main():
    """List the glyph crops that disagree with their nearest class centroid."""
    d = np.load(lp.GLYPHS)
    X, y, page = d["X"].astype(np.float32), d["y"], d["page"]
    X = X - X.mean(axis=1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    keep = np.ones(len(y), bool)
    for _ in range(3):  # centroids from the currently agreeing glyphs, so misaligned labels drop out
        cent = np.stack([X[keep & (y == c)].mean(axis=0) for c in range(lp.N)])
        cent /= np.linalg.norm(cent, axis=1, keepdims=True)
        sim = X @ cent.T
        pred = sim.argmax(axis=1)
        keep = pred == y
    bad = np.flatnonzero(pred != y)
    print(
        f"python {sys.version.split()[0]}; glyphs {len(y)}; cleaned-centroid agreement {1 - len(bad) / len(y):.4f}; "
        f"disagreements {len(bad)}"
    )
    print(
        "  most common (label -> image class):",
        Counter((lp.LATIN[y[i]], lp.LATIN[pred[i]]) for i in bad).most_common(12),
    )
    print("  by page:", Counter(page[bad].tolist()).most_common(12))
    np.save(lp.RESULTS / "d1_bad.npy", bad)


if __name__ == "__main__":
    sys.exit(main())
