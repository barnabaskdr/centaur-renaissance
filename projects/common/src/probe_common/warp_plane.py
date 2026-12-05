"""Siraj, Chyba and Tremaine's (2025) position-conditioned von Mises likelihood for the mean plane of orbit poles,
its free-plane fit against the invariable pole, and pole draws on the circle each position allows."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import i0e

INV_I, INV_NODE = 1.6, 107.0  # invariable plane in ecliptic coordinates, as Siraj et al. state


def pole(i: np.ndarray, node: np.ndarray) -> np.ndarray:
    """Return unit orbit normals for inclinations and nodes in degrees."""
    i, node = np.radians(i), np.radians(node)
    return np.stack([np.sin(i) * np.sin(node), -np.sin(i) * np.cos(node), np.cos(i)], axis=-1)


INV = pole(i=np.array(INV_I), node=np.array(INV_NODE))


def loglike(jh: np.ndarray, rh: np.ndarray, m: np.ndarray, g: float) -> float:
    """Return the log-likelihood of poles jh about mean pole m at concentration g, given unit positions rh."""
    x = g * np.linalg.norm(np.cross(m, rh), axis=1)
    return float(g * (jh @ m).sum() - (np.log(i0e(x)) + x).sum())


def fit_warp(jh: np.ndarray, rh: np.ndarray) -> tuple[float, np.ndarray, float, float]:
    """Return dlogL of a free mean plane against the invariable one, the plane's pole, gamma and the null gamma."""
    i, node = np.meshgrid(np.arange(0, 41, 2.0), np.arange(0, 360, 6.0), indexing="ij")
    ms = pole(i=i.ravel(), node=node.ravel())
    gs = np.exp(np.linspace(0, np.log(80), 40))
    x = gs[None, :, None] * np.linalg.norm(np.cross(ms[:, None, :], rh[None]), axis=-1)[:, None, :]
    ll = gs[None, :] * (ms @ jh.T).sum(-1)[:, None] - (np.log(i0e(x)) + x).sum(-1)
    a, b = np.unravel_index(ll.argmax(), ll.shape)

    def neg(p: np.ndarray) -> float:
        return -loglike(jh=jh, rh=rh, m=pole(i=np.array(p[1]), node=np.array(p[2])), g=float(np.exp(p[0])))

    res = minimize(neg, [np.log(gs[b]), i.ravel()[a], node.ravel()[a]], method="Nelder-Mead")
    null = minimize_scalar(
        lambda lg: -loglike(jh=jh, rh=rh, m=INV, g=float(np.exp(lg))), bounds=(-3, 6), method="bounded"
    )
    m = pole(i=np.array(res.x[1]), node=np.array(res.x[2]))
    return -res.fun + null.fun, m, float(np.exp(res.x[0])), float(np.exp(null.x))


def draw_poles(rh: np.ndarray, centre: np.ndarray, gamma: float, rng: np.random.Generator) -> np.ndarray:
    """Draw one pole per position on the circle perpendicular to it, von Mises about the projected centre."""
    proj = centre - (rh @ centre)[:, None] * rh
    sin_t = np.linalg.norm(proj, axis=1)
    u = proj / sin_t[:, None]
    v = np.cross(rh, u)
    phi = rng.vonmises(0.0, gamma * sin_t)
    return np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v
