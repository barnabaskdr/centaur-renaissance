"""Waveform helpers shared by the ocean-warming probes. The probes' fetch and station-coordinate helpers stay their own:
they differ in merge order, client timeout and cache key, which a shared version would change.
"""

import numpy as np


def xcorr(a: np.ndarray, b: np.ndarray, maxlag: int) -> tuple[float, float]:
    """Return the normalised CC peak of equal-length arrays within +-maxlag samples, and its parabola-refined lag."""
    a = (a - a.mean()) / (np.linalg.norm(a - a.mean()) + 1e-30)
    b = (b - b.mean()) / (np.linalg.norm(b - b.mean()) + 1e-30)
    full = np.correlate(b, a, mode="full")
    mid = len(a) - 1
    seg = full[mid - maxlag : mid + maxlag + 1]
    k = int(np.argmax(seg))
    lag = float(k - maxlag)
    if 0 < k < len(seg) - 1:
        y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            lag += 0.5 * (y0 - y2) / den
    return float(seg[k]), lag
