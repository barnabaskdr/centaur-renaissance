"""The planted-body grid every mover search passes before any real detection is linked (params.yaml mover_injection):
two-body orbits, bound or interstellar, spinning, binary or fuzzy, drawn over a sky box. A survey adapter observes
them and writes truth.npz: draw()'s fields plus findable, confused and snr, each (time row, body), and the time rows'
mjd; findable means the body was observable there at mover_injection findable_snr. mover_score reads it."""

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time

from probe_common.mover_link import GM, KMS

KINDS = ("plain", "binary", "fuzzy", "interstellar")
STEP = 2.0  # days per RK4 step


def orbits(
    mjd: np.ndarray, *, u0: np.ndarray, vinf: np.ndarray, rng: np.random.Generator, k: dict
) -> dict[str, np.ndarray]:
    """Return elements and (time, body, 3) geocentric unit vectors from u0 at mjd.min(); vinf > 0 (au/day) unbound."""
    if k["inclination"] != "uniform":
        raise ValueError("mover_injection.inclination: only 'uniform' (orbit plane turned about the line of sight)")
    n = len(u0)
    r0 = np.exp(rng.uniform(*np.log(k["plant_au"]), n))
    e = rng.uniform(*k["eccentricity"], n)
    ecc_anom = rng.uniform(0, 2 * np.pi, n)
    a = r0 / (1 - e * np.cos(ecc_anom))
    t = Time(mjd, format="mjd")
    earth = get_body_barycentric("earth", t).xyz.to("au").value.T
    sun = get_body_barycentric("sun", t).xyz.to("au").value.T
    first = int(np.argmin(mjd))
    e0 = earth[first] - sun[first]
    eu = u0 @ e0
    r = e0[None] + (-eu + np.sqrt(eu**2 - e0 @ e0 + r0**2))[:, None] * u0
    rhat = r / np.linalg.norm(r, axis=1, keepdims=True)
    side = np.cross(rhat, rng.normal(size=(n, 3)))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    psi = rng.uniform(0, 2 * np.pi, n)
    that = np.cos(psi)[:, None] * side + np.sin(psi)[:, None] * np.cross(rhat, side)
    vr = np.sqrt(GM * a) * e * np.sin(ecc_anom) / r0
    vt = np.sqrt(GM * a * (1 - e**2)) / r0
    v = vr[:, None] * rhat + vt[:, None] * that
    free = vinf > 0  # interstellar: excess speed vinf in an isotropic direction
    way = rng.normal(size=(n, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    v[free] = np.sqrt(vinf[free] ** 2 + 2 * GM / r0[free])[:, None] * way[free]
    h = np.cross(r, v)
    energy = (v**2).sum(1) / 2 - GM / r0
    a = np.where(free, -GM / (2 * energy), a)
    e = np.where(free, np.sqrt(1 + 2 * energy * (h**2).sum(1) / GM**2), e)
    inc = np.degrees(np.arccos(h[:, 2] / np.linalg.norm(h, axis=1)))  # to the equator; the cell is near the ecliptic

    def acc(x: np.ndarray) -> np.ndarray:
        return -GM * x / np.linalg.norm(x, axis=1, keepdims=True) ** 3

    pos, now = np.empty((len(mjd), n, 3)), mjd.min()
    for i in np.argsort(mjd):
        steps = max(1, int(np.ceil((mjd[i] - now) / STEP)))
        dt = (mjd[i] - now) / steps
        for _ in range(steps if mjd[i] > now else 0):
            k1v, k1x = acc(r), v
            k2v, k2x = acc(r + dt / 2 * k1x), v + dt / 2 * k1v
            k3v, k3x = acc(r + dt / 2 * k2x), v + dt / 2 * k2v
            k4v, k4x = acc(r + dt * k3x), v + dt * k3v
            r, v = r + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x), v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        now, pos[i] = mjd[i], r
    geo = pos + sun[:, None] - earth[:, None]
    return {"d": r0, "a": a, "e": e, "inc": inc, "g": geo / np.linalg.norm(geo, axis=2, keepdims=True)}


def draw(
    mjd: np.ndarray, *, ra_box: np.ndarray, dec_box: np.ndarray, n: int, rng: np.random.Generator, k: dict
) -> dict[str, np.ndarray]:
    """Draw n bodies starting in a sky box (degrees) and return truth.npz's grid fields over mjd, sorted."""
    ra, dec = np.radians(rng.uniform(*ra_box, n)), np.radians(rng.uniform(*dec_box, n))
    u0 = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    shares = [k["binary_share"], k["fuzzy_share"], k["interstellar_share"]]
    kind = rng.choice(len(KINDS), size=n, p=[1 - sum(shares), *shares])
    vinf = np.where(kind == 3, rng.uniform(*k["plant_vinf_kms"], n) * KMS, 0.0)
    orb = orbits(mjd, u0=u0, vinf=vinf, rng=rng, k=k)
    g = orb.pop("g")
    vmag = rng.uniform(*k["plant_mag"], n)
    amp, hours, phase = (
        rng.uniform(*k["spin_amp_mag"], n),
        rng.uniform(*k["spin_hours"], n),
        rng.uniform(0, 2 * np.pi, n),
    )
    dv = amp / 2 * np.sin(2 * np.pi * mjd[:, None] * 24 / hours + phase)
    form = np.c_[np.where(kind == 1, rng.uniform(*k["binary_sep_px"], n), 0.0), rng.uniform(0, 2 * np.pi, n),
                 np.where(kind == 1, rng.uniform(*k["binary_ratio"], n), 0.0),
                 np.where(kind == 2, rng.uniform(*k["coma_px"], n), 0.0)]  # fmt: skip
    gra = np.degrees(np.arctan2(g[..., 1], g[..., 0])) % 360
    gdec = np.degrees(np.arcsin(np.clip(g[..., 2], -1, 1)))
    span = max(mjd[-1] - mjd[0], 1)
    cosd = np.cos(np.radians(gdec[0]))
    rate = np.hypot((gra[-1] - gra[0] + 180) % 360 - 180, (gdec[-1] - gdec[0]) / cosd) * cosd * 3600 / span / 24
    return {"mjd": mjd, "v": vmag, "dv": dv, "ra": gra, "dec": gdec, "rate": rate, "kind": kind, "amp": amp,
            "form": form, "vinf": vinf / KMS, **orb}  # fmt: skip
