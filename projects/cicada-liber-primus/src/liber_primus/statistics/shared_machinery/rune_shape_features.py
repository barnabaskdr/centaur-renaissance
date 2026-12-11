"""Round #514's third part: runes as shapes and surfaces. Features come from the mean crop of each rune in the glyph
store; the surface statistics embed the 29 runes from the bigram table's residuals, so no layout is assumed.
"""

import numpy as np
from ripser import ripser

from liber_primus.core import gematria as lp

N = lp.N
NEAR = 29


def shape_table() -> dict[str, np.ndarray]:
    """Read per-rune mean crops: X holds 48×48 crops with ink at 1, y the rune index."""
    z = np.load(lp.GLYPHS)
    crops = np.stack([z["X"][z["y"] == r].mean(axis=0) for r in range(N)]).reshape(N, 48, 48)
    flat = crops.reshape(N, -1)
    unit = flat / np.linalg.norm(flat, axis=1, keepdims=True)
    dist = 1 - unit @ unit.T
    upper = np.triu_indices(N, 1)
    near = np.argsort(dist[upper])[:NEAR]
    u, s, _ = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
    return {
        "dist": dist,
        "near": np.array([upper[0][near], upper[1][near]]),
        "ink": flat.sum(axis=1),
        "lr": np.abs(crops - crops[:, :, ::-1]).sum(axis=(1, 2)),
        "tb": np.abs(crops - crops[:, ::-1, :]).sum(axis=(1, 2)),
        "pc": (u * s)[:, :3],
    }


def torus_steps() -> np.ndarray:
    """Return the length of each step mod 29 on the twisted torus Z[i]/(5+2i), where i is 12 mod 29."""
    out = np.full(N, np.inf)
    for x in range(-14, 15):
        for y in range(-14, 15):
            r = (x + 12 * y) % N
            out[r] = min(out[r], float(np.hypot(x, y)))
    return out


TORUS = torus_steps()


def peak(v: np.ndarray) -> float:
    """Return the log ratio of the highest spectral peak to the variance."""
    return float(np.log((np.abs(np.fft.rfft(v - v.mean(), 2**15))[1:] ** 2).max() / (len(v) * v.var())))


def autocorr(v: np.ndarray, *, lags: int = 5) -> float:
    """Return the largest absolute autocorrelation over the first lags."""
    v = (v - v.mean()) / v.std()
    return float(max(abs((v[k:] * v[:-k]).mean()) for k in range(1, lags + 1)))


def surface(sym: np.ndarray) -> dict[str, float]:
    """Return the persistence statistics of the rune embedding."""
    vals, vecs = np.linalg.eigh(sym)
    top = np.argsort(-np.abs(vals))[:4]
    pts = vecs[:, top] * np.sqrt(np.abs(vals[top]))
    dgm = ripser(pts / np.linalg.norm(pts, axis=1).max(), maxdim=2)["dgms"]
    h1 = np.sort(np.diff(dgm[1], axis=1).ravel())[::-1] if len(dgm[1]) else np.zeros(1)
    h2 = np.diff(dgm[2], axis=1).max() if len(dgm[2]) else 0.0
    return {
        "U3 residual table, largest eigenvalue": float(np.abs(vals[top[0]])),
        "U3 residual table, second eigenvalue": float(np.abs(vals[top[1]])),
        "U3 H1 longest loop": float(h1[0]),
        "U3 H1 second loop": float(h1[1]) if len(h1) > 1 else 0.0,
        "U3 H2 longest void": float(h2),
    }


def stats_shape(c: np.ndarray, *, lay, shape: dict[str, np.ndarray]) -> dict[str, float]:
    """Return the shape and surface statistics of a ciphertext."""
    same = lay.seg[1:] == lay.seg[:-1]
    a, b = c[:-1][same], c[1:][same]
    t = np.bincount(a * N + b, minlength=N * N).reshape(N, N).astype(float)
    e = np.outer(t.sum(axis=1), t.sum(axis=0)) / t.sum()
    r = (t - e) / np.sqrt(np.maximum(e, 1e-9))
    np.fill_diagonal(r, 0.0)
    sym = (r + r.T) / 2
    dist, upper = shape["dist"], np.triu_indices(N, 1)
    dbl = np.diag(t)
    out = {
        "U3 Mantel, shape distance against bigram residual": float(np.corrcoef(dist[upper], sym[upper])[0, 1]),
        "U3 pairs among the 29 most alike in shape": float((t + t.T)[shape["near"][0], shape["near"][1]].sum()),
        "U3 doublets per rune against ink": float(np.corrcoef(dbl, shape["ink"])[0, 1]),
        "U3 doublets per rune against left-right asymmetry": float(np.corrcoef(dbl, shape["lr"])[0, 1]),
        "U3 doublets per rune against top-bottom asymmetry": float(np.corrcoef(dbl, shape["tb"])[0, 1]),
        "U3 twisted-torus step": float(TORUS[(b - a) % N].mean()),
    }
    for lag in (1, 2, 3):
        out[f"U3 shape step at lag {lag}"] = float(dist[c[:-lag], c[lag:]].mean())
    for i in range(3):
        v = shape["pc"][c, i]
        out[f"U3 shape component {i + 1} periodogram peak"] = peak(v)
        out[f"U3 shape component {i + 1} autocorrelation, lags 1-5"] = autocorr(v)
    return out | surface(sym)
