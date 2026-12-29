"""A linker over any survey's detections (u, mjd, epoch, night, snr per row), from a mover search's frozen refetch
linker: each pair of epochs on different nights links at bound speeds, then the band's excess, a third on the pair's
parallax segment seeds a track, and tracks grow epoch by epoch to a band's Prior.min_nights, in resumable parts. An
adapter writes the list and, for a ground site, passes its EarthLocation; link_band packs one band's tracklets."""

import itertools
import json
import shutil
import time
import zipfile
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import BinaryIO

import numpy as np
from astropy.coordinates import EarthLocation, get_body_barycentric
from astropy.time import Time
from scipy.spatial import ConvexHull, KDTree

GM = 0.01720209895**2  # the Sun's, au^3 per day^2
KMS = 86400 / 1.495978707e8  # au per day in one km/s
ARCSEC = 206264.8
GAP = 60.0  # days between seasons, as the slow-mover search's season_stack
QUERY = 20_000  # KD-tree queries at a time, so their Python neighbour lists stay small
CHUNK = 200_000  # pairs gated at a time
SEG = 16  # third-epoch segment pieces, in tol, each one ball query before the exact capsule cut
SHIFT = (60.0, 300.0)  # arcsec range of the sky-shift null's per-epoch offset, far past any linking tolerance
BLOCK = 500_000  # triplets checked and extended at a time inside a worker
WORKERS = 3  # processes per season link; KD-tree queries run single-threaded inside them
DEFLATE = 4  # zip level of every saved array; link rows shrink to about 0.13 of their size
PART = 25_000_000  # seed product per resumable job; a 150M part of a 46-night epoch pair ran 6,789 s single-thread


@dataclass(frozen=True, slots=True)
class Prior:
    """One distance band's linking prior: au range, per-axis tolerance in arcsec and parallax grid points."""

    d_range: tuple[float, float]
    tol: float
    grid: int
    pair_cap: int
    min_nights: int
    seed_snr: float
    q_steps: int
    false_max: float
    inner_max: float
    vinf: float  # au per day of hyperbolic excess speed the speed limits allow; 0 is bound orbits only

    @property
    def p_fit(self) -> tuple[float, float]:
        """Return the 1/au range a fit may reach, with the slow-mover search's 10% slack for edge movers."""
        return 1 / (self.d_range[1] * 1.1), 1 / (self.d_range[0] * 0.9)


def priors(k: dict) -> list[Prior]:
    """Return one Prior per distance band of a linker knob block (params.yaml wide_rate's shape)."""
    return [
        Prior(d_range=(float(lo), float(hi)), tol=k["tol_arcsec"], grid=k["grid_points"], pair_cap=k["pair_cap"],
              min_nights=k["chain_nights"], seed_snr=k["seed_snr"],
              q_steps=k["q_steps"],
              false_max=k["third_false_max"], inner_max=k["inner_false_max"],
              vinf=vinf * KMS)
        for lo, hi, vinf in k["bands_au"]
    ]  # fmt: skip


class Earth:
    """The observer's barycentric position, tabulated over the given times and interpolated (under 1e-7 au)."""

    def __init__(self, mjd: np.ndarray, *, site: EarthLocation | None = None) -> None:
        # A site turns once a day about the geocentre, so its table steps five times finer.
        self.t = np.arange(mjd.min() - 1, mjd.max() + 1, 0.05 if site is None else 0.01)
        t = Time(self.t, format="mjd")
        self.xyz = get_body_barycentric("earth", t).xyz.to("au").value.T
        if site is not None:
            self.xyz += site.get_gcrs_posvel(t)[0].xyz.to("au").value.T

    def __call__(self, t: np.ndarray) -> np.ndarray:
        """Return positions (..., 3) in au at times t."""
        return np.stack([np.interp(t, self.t, self.xyz[:, k]) for k in range(3)], -1)


def mu_max(p: np.ndarray | float, *, vinf: float) -> np.ndarray:
    """Return the largest heliocentric proper motion, arcsec per day, at parallax factor p (1/au) and excess vinf."""
    return np.sqrt(2 * GM * p + vinf**2) / (1 / p - 1) * ARCSEC


def q_max(p: np.ndarray | float, *, vinf: float) -> np.ndarray:
    """Return the largest |dP/dt|, 1/au per day, at parallax factor p: the speed limit times p squared."""
    return np.sqrt(2 * GM * np.asarray(p) + vinf**2) * np.asarray(p) ** 2


def seasons(mjd: np.ndarray) -> list[np.ndarray]:
    """Split exposure indices, in time order, into seasons at gaps longer than GAP days."""
    order = np.argsort(mjd)
    return np.split(order, np.flatnonzero(np.diff(mjd[order]) > GAP) + 1)


def rotate(det: dict[str, np.ndarray], *, seed: int) -> None:
    """Null: turn each epoch's peaks about the cell's mean direction by an angle of its own, in place."""
    axis = det["u"].mean(0) / np.linalg.norm(det["u"].mean(0))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rng = np.random.default_rng(seed)
    for e in np.unique(det["epoch"]):
        a = rng.uniform(0, 2 * np.pi)
        m = det["epoch"] == e
        det["u"][m] = det["u"][m] @ (np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k).T


def shift(det: dict[str, np.ndarray], *, seed: int) -> None:
    """Null: move each epoch's peaks rigidly by an offset of its own, keeping each night's clustering, in place."""
    axis = det["u"].mean(0) / np.linalg.norm(det["u"].mean(0))
    east, north = _frames(axis[None])
    rng = np.random.default_rng(seed)
    for e in np.unique(det["epoch"]):
        r, a = rng.uniform(*SHIFT), rng.uniform(0, 2 * np.pi)
        m = det["epoch"] == e
        det["u"][m] += (r * np.cos(a) * east + r * np.sin(a) * north) / ARCSEC
        det["u"][m] /= np.linalg.norm(det["u"][m], axis=1, keepdims=True)


def density(det: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return each epoch and its peaks per square arcsec over the convex hull of the cell's peaks."""
    axis = det["u"].mean(0) / np.linalg.norm(det["u"].mean(0))
    east, north = _frames(axis[None])
    area = ConvexHull(np.c_[det["u"] @ east[0], det["u"] @ north[0]] * ARCSEC).volume
    eps, n = np.unique(det["epoch"], return_counts=True)
    return eps, n / area


# One worker's season state, set by _init; "threads" is the KD-tree query threads (WORKERS outside a pool, 1 inside).
_POOL: dict = {"threads": WORKERS}


def _init(det: dict, *, idx: np.ndarray, earth: Earth, prior: Prior) -> None:
    eps = np.unique(det["epoch"][idx])
    eps = eps[np.argsort([np.median(det["mjd"][idx][det["epoch"][idx] == e]) for e in eps])]
    members = [idx[det["epoch"][idx] == e] for e in eps]
    seeds = [m[det["snr"][m] >= prior.seed_snr] for m in members]  # pairs start only from these; thirds take all
    faint = [m[det["snr"][m] < prior.seed_snr] for m in members]
    _POOL.update(det=det, earth=earth, prior=prior, eps=eps, members=members, seeds=seeds, faint=faint,
                 night=np.array([det["night"][m[0]] for m in members]),
                 trees=[KDTree(det["u"][m]) for m in members], seed_trees=[KDTree(det["u"][m]) for m in seeds],
                 faint_trees=[KDTree(det["u"][m]) for m in faint],
                 area=np.array([_hull_area(det["u"][m]) for m in members]))  # fmt: skip


# Square arcsec of the peaks' convex hull on their tangent plane; an epoch may cover a corner of the cell only.
def _hull_area(u: np.ndarray) -> float:
    east, north = _frames((u.mean(0) / np.linalg.norm(u.mean(0)))[None])
    return float(ConvexHull(np.c_[u @ east[0], u @ north[0]] * ARCSEC).volume) if len(u) >= 3 else np.inf


def _worker(det: dict, idx: np.ndarray, earth: Earth, prior: Prior) -> None:
    _POOL["threads"] = 1
    _init(det, idx=idx, earth=earth, prior=prior)


# Triplets seeded by epoch pair (i, j) from every n-th anchor from k, an anchor-batching record or None, log lines.
def _pair_job(i: int, j: int, k: int, n: int) -> tuple[np.ndarray, dict | None, str]:
    g = _POOL
    prior, eps = g["prior"], g["eps"]
    found, split, msgs = [np.zeros((0, len(eps)), np.int32)], None, []
    # Bound speeds first: an unbound limit near the Sun widens radii past every cap, losing bound bodies too.
    for tier in dict.fromkeys([replace(prior, vinf=0.0), prior]):
        rows, n_pairs, total, n_trips, batches = _tier(i=i, j=j, part=(k, n), prior=tier)
        name = f"epoch pair {eps[i]}-{eps[j]} part {k + 1}/{n} at {tier.vinf / KMS:.0f} km/s"
        if batches > 1:
            msgs.append(f"✂️ {name}: {total} candidate pairs in {batches} anchor batches")
            split = {"epochs": [int(eps[i]), int(eps[j])], "candidates": total, "vinf_kms": tier.vinf / KMS,
                     "batches": batches, "part": [k + 1, n]}  # fmt: skip
        found.append(rows)
        msgs.append(f"  {name}: {n_pairs} of {total} pairs, {n_trips} triplets, {len(rows)} kept")
    return np.unique(np.concatenate(found), axis=0), split, "\n".join(msgs)


# Seed triplets of one epoch pair and speed tier; return the grown rows, pairs kept, candidates, triplets, batches.
def _tier(*, i: int, j: int, part: tuple[int, int], prior: Prior) -> tuple[np.ndarray, int, int, int, int]:
    g = _POOL
    det, eps, night = g["det"], g["eps"], g["night"]
    a_ids = g["seeds"][i][part[0] :: part[1]]
    na, nb, plo, phi, total, batches = _batched(det, a_ids=a_ids, b_ids=g["seeds"][j], tree=g["seed_trees"][j],
                                                earth=g["earth"], prior=prior)  # fmt: skip
    a, b = a_ids[na], g["seeds"][j][nb]
    order = np.argsort(eps)  # eps is in time order, not value order
    kept, n_trips = [np.zeros((0, len(eps)), np.int32)], 0
    # a seed triplet comes from its outer pair, its middle interpolated under a looser cap than an extrapolation's
    for c in range(len(eps)):
        inner = i < c < j
        ids, tree = (g["members"][c], g["trees"][c]) if inner else (g["faint"][c], g["faint_trees"][c])
        if night[c] in (night[i], night[j]) or not len(a) or not len(ids):
            continue
        per = g["area"][c] / len(ids)  # arcsec^2 per chance peak
        cap = (prior.inner_max if inner else prior.false_max) * per
        for p in range(0, len(a), CHUNK):
            sl = slice(p, p + CHUNK)  # pairs by chunk: one epoch pair's triplets at once took 17 GB a worker
            trips = _thirds(det, a=a[sl], b=b[sl], plo=plo[sl], phi=phi[sl], c_ids=ids, tree=tree, earth=g["earth"],
                            prior=prior, floor=0.0, cap=cap)  # fmt: skip
            n_trips += len(trips)
            for s in range(0, len(trips), BLOCK):
                block = trips[s : s + BLOCK]
                rows = np.full((len(block), len(eps)), -1)
                np.put_along_axis(rows, order[np.searchsorted(eps[order], det["epoch"][block])], block, axis=1)
                kept.append(_grow(rows, need=prior.min_nights).astype(np.int32))
        kept = [np.unique(np.concatenate(kept), axis=0)]  # one triplet's growth is often another's
    return kept[0], len(a), total, n_trips, batches


# Check triplet rows, then extend the passing ones epoch by epoch; return the rows spanning need nights.
def _grow(rows: np.ndarray, *, need: int) -> np.ndarray:
    g = _POOL
    det, earth, prior, members, trees = g["det"], g["earth"], g["prior"], g["members"], g["trees"]
    ok, coef = check(det, rows=rows, earth=earth, prior=prior)
    rows, coef = rows[ok], coef[ok]
    for s in range(len(members)):
        open_ = rows[:, s] < 0
        if not open_.any():
            continue
        r = np.where(rows >= 0, rows, rows.max(1, keepdims=True))[open_]
        first = r[np.arange(len(r)), np.argmin(np.where(rows[open_] >= 0, det["mjd"][r], np.inf), axis=1)]
        u0, t0 = det["u"][first], det["mjd"][first]
        east, north = _frames(u0)
        ts = np.median(det["mjd"][members[s]])
        c = coef[open_]
        rf = -_onto(earth(ts) - earth(t0), east=east, north=north)
        dt = (ts - t0)[:, None]
        bend = 0.5 * _pull(earth(t0), u0=u0, east=east, north=north, p=c[:, 2]) + c[:, 5:6] * c[:, 3:5] / c[:, 2:3]
        pos = c[:, :2] + (c[:, 2:3] + c[:, 5:6] * dt) * rf + c[:, 3:5] * dt + bend * dt**2
        # Within tol, not 2 tol: the fit absorbs a 2" noise peak on a night the body is missing, polluting the track
        dist, k = trees[s].query(
            _sky(u0, pos=pos, east=east, north=north), distance_upper_bound=prior.tol / ARCSEC,
            workers=g["threads"],
        )  # fmt: skip
        hit = np.isfinite(dist)
        if not hit.any():
            continue
        trial = rows[open_][hit].copy()
        trial[:, s] = members[s][k[hit]]
        good, newc = check(det, rows=trial, earth=earth, prior=prior)
        where = np.flatnonzero(open_)[hit][good]
        rows[where], coef[where] = trial[good], newc[good]
    return rows[_nights(det, rows=rows) >= need]


def _nights(det: dict, *, rows: np.ndarray) -> np.ndarray:
    n = np.sort(np.where(rows >= 0, det["night"][np.maximum(rows, 0)], -1), axis=1)
    return ((np.diff(n, axis=1) != 0) & (n[:, 1:] >= 0)).sum(1) + (n[:, 0] >= 0)


def _frames(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    east = np.cross([0.0, 0.0, 1.0], u)
    east /= np.linalg.norm(east, axis=-1, keepdims=True)
    return east, np.cross(u, east)


def _onto(v: np.ndarray, *, east: np.ndarray, north: np.ndarray) -> np.ndarray:
    return np.stack([(v * east).sum(-1), (v * north).sum(-1)], -1) * ARCSEC


def _sky(u0: np.ndarray, *, pos: np.ndarray, east: np.ndarray, north: np.ndarray) -> np.ndarray:
    q = u0 + (pos[..., :1] * east + pos[..., 1:] * north) / ARCSEC
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# Return (query row, tree row) of every tree point within r (scalar or per point) of each query point, in blocks.
def _ball(tree: KDTree, *, pts: np.ndarray, r: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qi, ti = [np.zeros(0, int)], [np.zeros(0, int)]
    rr = np.broadcast_to(r, len(pts))
    for s in range(0, len(pts), QUERY):
        hits = tree.query_ball_point(pts[s : s + QUERY], r=rr[s : s + QUERY], workers=_POOL["threads"])
        n = np.fromiter(map(len, hits), int, len(hits))
        qi.append(s + np.repeat(np.arange(len(hits)), n))
        ti.append(np.fromiter(itertools.chain.from_iterable(hits), int, n.sum()))
    return np.concatenate(qi), np.concatenate(ti)


# Weighted least-squares design of (x0e, x0n, P, mue, mun) for t, w (n, k), rf (n, k, 2): one inverse per batch,
# since every fit in check shares it.
def _design(t: np.ndarray, *, rf: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    one, zero = np.ones_like(t), np.zeros_like(t)
    ae, an = np.stack([one, zero, rf[..., 0], t, zero], -1), np.stack([zero, one, rf[..., 1], zero, t], -1)
    ww = np.concatenate([w, w], 1)
    a = np.concatenate([ae, an], 1) * ww[..., None]
    at = a.transpose(0, 2, 1)
    return ae, an, at * ww[:, None], np.linalg.inv(at @ a + 1e-9 * np.eye(5))


# Fit xy (n, k, 2) on a _design; return coef and residuals (n, k, 2), zero where w is.
def _fit(xy: np.ndarray, *, design: tuple, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ae, an, atw, inv = design
    y = np.concatenate([xy[..., 0], xy[..., 1]], 1)
    coef = (inv @ (atw @ y[..., None]))[..., 0]
    res = np.stack([(ae @ coef[..., None])[..., 0], (an @ coef[..., None])[..., 0]], -1) - xy
    return coef, np.where(w[..., None] > 0, res, 0.0)


# Return anchor and partner rows whose offset some (P, mu) in the band explains, each pair's P interval, and whether
# the candidate count passed pair_cap (then nothing is returned for this epoch pair).
def _pairs(
    det: dict, *, a_ids: np.ndarray, b_ids: np.ndarray, tree: KDTree, earth: Earth, prior: Prior
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    pgrid = np.linspace(*prior.p_fit, prior.grid)  # the range check() accepts, not the bare band
    dp = pgrid[1] - pgrid[0]
    ua, ta = det["u"][a_ids], det["mjd"][a_ids]
    east, north = _frames(ua)
    tb = np.median(det["mjd"][b_ids])
    rf = -_onto(earth(tb) - earth(ta), east=east, north=north)
    dt = np.abs(tb - ta)
    wide = q_max(prior.p_fit[1], vinf=prior.vinf) * dt  # P drifts by at most this between the two epochs
    mid, half = pgrid.mean(), (0.5 * (pgrid[-1] - pgrid[0]) + wide) * np.linalg.norm(rf, axis=1)
    radius = (
        half + mu_max(pgrid[-1], vinf=prior.vinf) * dt + 3 * prior.tol
    )  # per anchor: near bands' reflex spreads it widely
    pts = _sky(ua, pos=mid * rf, east=east, north=north)
    total = int(tree.query_ball_point(pts, r=radius / ARCSEC, return_length=True, workers=_POOL["threads"]).sum())
    if total > prior.pair_cap:
        empty = np.zeros(0, int)
        return empty, empty, np.zeros(0), np.zeros(0), total
    na, nb = _ball(tree, pts=pts, r=radius / ARCSEC)
    keep, lo, hi = [], [], []
    slack, reach = np.sqrt(2) * prior.tol, mu_max(pgrid, vinf=prior.vinf)
    for s in range(0, len(na), CHUNK):
        a, b = na[s : s + CHUNK], nb[s : s + CHUNK]
        delta = _onto(det["u"][b_ids[b]] - ua[a], east=east[a], north=north[a])
        r2, dot, d2 = (rf[a] ** 2).sum(1), (delta * rf[a]).sum(1), (delta**2).sum(1)
        tol = slack + (dp + wide[a]) * np.sqrt(r2)
        # |delta - P rf|^2 is quadratic in P: its minimum over the band against the widest reach is a superset cut
        pc = np.clip(dot / np.maximum(r2, 1e-12), pgrid[0], pgrid[-1])
        near = np.flatnonzero(d2 - 2 * pc * dot + pc**2 * r2 <= (reach[-1] * dt[a] + tol) ** 2)
        miss2 = d2[near, None] - 2 * pgrid[None] * dot[near, None] + pgrid[None] ** 2 * r2[near, None]
        ok = miss2 <= (reach[None] * dt[a[near], None] + tol[near, None]) ** 2
        good = ok.any(1)
        ok = ok[good]
        keep.append(s + near[good])
        lo.append(pgrid[ok.argmax(1)] - dp - wide[a[near[good]]])
        hi.append(pgrid[prior.grid - 1 - ok[:, ::-1].argmax(1)] + dp + wide[a[near[good]]])
    k = np.concatenate([*keep, np.zeros(0, int)])
    return na[k], nb[k], np.concatenate([*lo, np.zeros(0)]), np.concatenate([*hi, np.zeros(0)]), total


# _pairs over anchor batches small enough for pair_cap, split until each fits; anchor rows index the whole a_ids.
def _batched(
    det: dict, *, a_ids: np.ndarray, b_ids: np.ndarray, tree: KDTree, earth: Earth, prior: Prior
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    na, nb, plo, phi, total = _pairs(det, a_ids=a_ids, b_ids=b_ids, tree=tree, earth=earth, prior=prior)
    if total <= prior.pair_cap or len(a_ids) < 2:
        return na, nb, plo, phi, total, 1
    parts = [(h, _batched(det, a_ids=a_ids[h], b_ids=b_ids, tree=tree, earth=earth, prior=prior))
             for h in np.array_split(np.arange(len(a_ids)), max(2, -(-total // prior.pair_cap)))]  # fmt: skip
    na, nb, plo, phi = (np.concatenate([h[p[0]] for h, p in parts]),
                        *(np.concatenate([p[k] for _, p in parts]) for k in (1, 2, 3)))  # fmt: skip
    return na, nb, plo, phi, total, sum(p[5] for _, p in parts)


# Return (a, b, c) rows where an epoch-c peak lies on the pair's P-segment, for pairs whose capsule is in (floor, cap].
def _thirds(
    det: dict, *, a: np.ndarray, b: np.ndarray, plo: np.ndarray, phi: np.ndarray, c_ids: np.ndarray, tree: KDTree,
    earth: Earth, prior: Prior, floor: float, cap: float,
) -> np.ndarray:  # fmt: skip
    ua, ta = det["u"][a], det["mjd"][a]
    east, north = _frames(ua)
    tb, tc = det["mjd"][b], np.median(det["mjd"][c_ids])
    rfb = -_onto(earth(tb) - earth(ta), east=east, north=north)
    rfc = -_onto(earth(tc) - earth(ta), east=east, north=north)
    ratio = ((tc - ta) / (tb - ta))[:, None]
    delta = _onto(det["u"][b] - ua, east=east, north=north)
    base, slope = delta * ratio, rfc - rfb * ratio  # position at c is base + P * slope
    start, span = base + plo[:, None] * slope, (phi - plo)[:, None] * slope  # the segment, start + f span, f in [0, 1]
    length = np.linalg.norm(span, axis=1)
    reach = 2 * prior.tol + q_max(np.minimum(phi, prior.p_fit[1]), vinf=prior.vinf) * np.abs(tc - ta) * np.linalg.norm(
        rfc - rfb, axis=1
    )  # plus dP/dt's shift
    reach += _bend_max(prior) * np.abs(tc - ta) * np.abs(tc - tb)  # and the curvature a chord through a, b misses
    pieces = np.maximum(1, np.ceil(length / (SEG * prior.tol))).astype(int)
    area = 2 * reach * length + np.pi * reach**2
    pieces[(area > cap) | (area <= floor)] = 0  # past cap: left to _grow's fitted orbit, which reaches it later
    trip = [np.zeros((0, 2), int)]
    for s in range(0, len(a), QUERY):  # by pair, so no pair's pieces span two blocks
        n = pieces[s : s + QUERY]
        rep = s + np.repeat(np.arange(len(n)), n)
        k = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
        mid = start[rep] + ((k + 0.5) / pieces[rep])[:, None] * span[rep]
        r = (0.5 * length[rep] / pieces[rep] + reach[rep]) / ARCSEC
        q, nc = _ball(tree, pts=_sky(ua[rep], pos=mid, east=east[rep], north=north[rep]), r=r)
        p = rep[q]
        key = np.unique(p.astype(np.int64) * len(c_ids) + nc)  # one row per (pair, c peak) found by several pieces
        p, nc = key // len(c_ids), key % len(c_ids)
        # keep c peaks within reach of the whole segment, the capsule the pieces' balls cover
        xy = _onto(det["u"][c_ids[nc]] - ua[p], east=east[p], north=north[p]) - start[p]
        f = np.clip((xy * span[p]).sum(1) / np.maximum(length[p] ** 2, 1e-12), 0, 1)
        near = np.linalg.norm(xy - f[:, None] * span[p], axis=1) <= reach[p]
        trip.append(np.c_[p[near], nc[near]])
    trip = np.concatenate(trip)
    return np.c_[a[trip[:, 0]], b[trip[:, 0]], c_ids[trip[:, 1]]]


def check(det: dict, *, rows: np.ndarray, earth: Earth, prior: Prior) -> tuple[np.ndarray, np.ndarray]:
    """Fit tracklets (n, slots, -1 empty) in their earliest member's frame; return pass mask and (x0, P, mu, Q) coef."""
    rows = np.take_along_axis(rows, np.argsort(rows < 0, axis=1, kind="stable"), 1)  # members first: fit no empty slot
    rows = rows[:, : max(1, int((rows >= 0).sum(1).max(initial=0)))]
    w = (rows >= 0).astype(float)
    r = np.where(rows >= 0, rows, rows.max(1, keepdims=True))
    t = det["mjd"][r]
    first = r[np.arange(len(r)), np.argmin(np.where(w > 0, t, np.inf), axis=1)]
    u0, t0 = det["u"][first], det["mjd"][first]
    east, north = _frames(u0)
    e, n = east[:, None], north[:, None]
    xy = _onto(det["u"][r] - u0[:, None], east=e, north=n)
    rf = -_onto(earth(t) - earth(t0)[:, None], east=e, north=n)
    tt = t - t0[:, None]
    t2 = tt[..., None] ** 2
    span = np.maximum(np.ptp(np.where(w > 0, t, t0[:, None]), axis=1), 1e-3)
    reach = np.maximum(np.linalg.norm(rf, axis=2).max(1), 1e-3)
    ok, coef = np.zeros(len(rows), bool), np.zeros((len(rows), 6))
    pf, tol = prior.p_fit, prior.tol
    top = float(q_max(pf[1], vinf=prior.vinf))
    e0 = earth(t0)
    # Q = dP/dt is fit apart (fit is linear in Q); P-dependent terms refine per pass, P held in band on short arcs.
    design = _design(tt, rf=rf, w=w)
    est, _ = _fit(xy, design=design, w=w)
    tc = tt - (w * tt).sum(1, keepdims=True) / w.sum(1, keepdims=True)
    for _ in range(4):
        p = np.clip(est[:, 2], *pf)
        xa = xy - 0.5 * t2 * _pull(e0, u0=u0, east=east, north=north, p=p)[:, None]
        speed = np.maximum(np.linalg.norm(est[:, 3:5], axis=1), 1e-30)
        mu = est[:, 3:5] * np.minimum(1, mu_max(p, vinf=prior.vinf) / speed)[:, None]
        trf = tt[..., None] * rf + t2 * (mu / p[:, None])[:, None]
        c0, r0 = _fit(xa, design=design, w=w)
        cq, rq = _fit(trf, design=design, w=w)
        qls = np.clip((r0 * rq).sum((1, 2)) / np.maximum((rq * rq).sum((1, 2)), 1e-30), -top, top)
        est = c0 - qls[:, None] * cq
        held = (est[:, 2] < pf[0]) | (est[:, 2] > pf[1])
        y = xa[held] - p[held, None, None] * rf[held] - qls[held, None, None] * trf[held]
        wt = (w * tc)[held, :, None]
        est[held, 2], est[held, 3:5] = p[held], (wt * y).sum(1) / (wt * tc[held, :, None]).sum(1)
    # residuals are affine in Q, so tol bounds it to an interval, scanned from its middle out
    on = (w[..., None] > 0) & (np.abs(rq) > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1, e2 = (r0 - tol) / rq, (r0 + tol) / rq
    qlo = np.maximum(np.where(on, np.minimum(e1, e2), -np.inf).max((1, 2)), -top)
    qhi = np.minimum(np.where(on, np.maximum(e1, e2), np.inf).min((1, 2)), top)
    flat = (w[..., None] > 0) & ~on & (np.abs(r0) > tol)
    live = (qhi >= qlo) & ~flat.any((1, 2))
    slack = np.sqrt(2) * tol
    # far bands allow |Q| far below the band-wide top, so 0 and the least-squares Q are tried before the scan
    pa, pq, pr = (_parts(y, t=tt, w=w) for y in (xa, trf, rf))
    fracs = sorted((np.arange(prior.q_steps) + 0.5) / prior.q_steps, key=lambda f: abs(f - 0.5))
    for f in [None, -1.0, *fracs]:
        todo = np.flatnonzero(~ok & live)
        lo, hi = qlo[todo], qhi[todo]
        q = np.clip(0.0 if f is None else qls[todo], lo, hi) if f is None or f < 0 else lo + f * (hi - lo)
        c = c0[todo] - q[:, None] * cq[todo]
        p, mu = c[:, 2], np.linalg.norm(c[:, 3:], axis=1)
        good = (p >= pf[0] - slack / reach[todo]) & (p <= pf[1] + slack / reach[todo])
        good &= (mu <= mu_max(np.clip(p, *pf), vinf=prior.vinf) + slack / span[todo]) & (
            np.abs(q) <= q_max(np.clip(p, *pf), vinf=prior.vinf)
        )
        # short arcs trade P for mu, so the free fit can leave the range that a fit held inside it meets
        redo = np.flatnonzero(~good)
        k = todo[redo]
        good[redo], c[redo] = _bounded(a=[x[k] for x in pa], b=[x[k] for x in pq], r=[x[k] for x in pr], w=w[k],
                                       span=span[k], q=q[redo], prior=prior)  # fmt: skip
        ok[todo[good]], coef[todo[good]] = True, np.c_[c[good], q[good]]
    return ok, coef


# Sky acceleration (n, 2), arcsec per day^2, of a body at parallax factor p along u0 from the Sun's pull, with the Sun
# taken at the barycentre (0.01 au off): its heliocentric offset from Earth's projects as Earth's does.
def _pull(e0: np.ndarray, *, u0: np.ndarray, east: np.ndarray, north: np.ndarray, p: np.ndarray) -> np.ndarray:
    r = np.linalg.norm(e0 + u0 / p[:, None], axis=1)
    return -GM * (p / r**3)[:, None] * _onto(e0, east=east, north=north)


# Largest t^2 coefficient of sky position, arcsec per day^2, in a band: half the pull at its nearest, plus Q mu / P
# with mu and Q sharing the speed limit.
def _bend_max(prior: Prior) -> float:
    p = prior.p_fit[1]
    return float(
        GM * p / (1 / p - 1) ** 3 * ARCSEC / 2 + mu_max(p, vinf=prior.vinf) * q_max(p, vinf=prior.vinf) / (2 * p)
    )


# Split y (n, k, 2) into its weighted straight-line residual, slope and intercept at t = 0; all three are linear in y.
def _parts(y: np.ndarray, *, t: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s0 = w.sum(1, keepdims=True)
    tc = t - (w * t).sum(1, keepdims=True) / s0
    mean = (w[..., None] * y).sum(1) / s0
    slope = (w[..., None] * tc[..., None] * y).sum(1) / (w * tc**2).sum(1)[:, None]
    return y - mean[:, None] - slope[:, None] * tc[..., None], slope, mean - slope * (t * w).sum(1)[:, None] / s0


# Fit (x0, P, mu) with P held in p_fit: residuals are affine in P, so tol bounds P to an interval, scanned for mu. The
# track is _parts of xy minus q times _parts of trf; rf's _parts give each quantity's slope in P.
def _bounded(
    *,
    a: list[np.ndarray],
    b: list[np.ndarray],
    r: list[np.ndarray],
    w: np.ndarray,
    span: np.ndarray,
    q: np.ndarray,
    prior: Prior,
) -> tuple[np.ndarray, np.ndarray]:
    tol, pf = prior.tol, prior.p_fit
    ra, ma, xa = (x - q.reshape(-1, *[1] * (x.ndim - 1)) * y for x, y in zip(a, b, strict=True))
    rb, mb, xb = r  # residual, mu and x0 at P are (ra - P rb, ma - P mb, xa - P xb)
    on = np.repeat(w[..., None] > 0, 2, axis=2) & (np.abs(rb) > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1, e2 = (ra - tol) / rb, (ra + tol) / rb
    lo = np.where(on, np.minimum(e1, e2), -np.inf).max((1, 2))
    hi = np.where(on, np.maximum(e1, e2), np.inf).min((1, 2))
    flat = (w[..., None] > 0) & (np.abs(rb) <= 1e-12)
    lo = np.where((flat & (np.abs(ra) > tol)).any((1, 2)), np.inf, np.maximum(lo, pf[0]))
    hi = np.minimum(hi, pf[1])
    # mu is affine in P, so only P within bound/|mb| of mu's minimum can pass; a band-wide grid stepped past it
    ok, coef = np.zeros(len(q), bool), np.zeros((len(q), 5))
    n = np.flatnonzero(hi >= lo)  # the rest fail whatever P; skipping them leaves every result as it was
    lo, hi, ma, mb, span, q = lo[n], hi[n], ma[n], mb[n], span[n], q[n]
    mbn = np.maximum(np.linalg.norm(mb, axis=1), 1e-12)
    pmin, slack = (ma * mb).sum(1) / mbn**2, np.sqrt(2) * tol / span
    edge = hi
    for _ in range(3):
        edge = np.minimum(hi, pmin + (mu_max(np.clip(edge, *pf), vinf=prior.vinf) + slack) / mbn)
    lo, hi = np.maximum(lo, pmin - (mu_max(np.clip(edge, *pf), vinf=prior.vinf) + slack) / mbn), edge
    grid = lo[:, None] + np.linspace(0, 1, prior.grid)[None] * np.maximum(hi - lo, 0)[:, None]
    mu = np.linalg.norm(ma[:, None] - grid[..., None] * mb[:, None], axis=2)
    bound = mu_max(np.clip(grid, *pf), vinf=prior.vinf) + np.sqrt(2) * tol / span[:, None]
    good = (mu <= bound) & (np.abs(q)[:, None] <= q_max(grid, vinf=prior.vinf)) & (hi >= lo)[:, None]
    pick = grid[np.arange(len(grid)), np.argmax(good, axis=1)]
    ok[n], coef[n] = good.any(1), np.c_[xa[n] - pick[:, None] * xb[n], pick, ma - pick[:, None] * mb]
    return ok, coef


def link_season(
    det: dict, *, idx: np.ndarray, earth: Earth, prior: Prior, resume: Path, workers: int = WORKERS
) -> tuple[int, list[dict]]:
    """Save one season's tracklets as resume/ parts of (tracklet, epoch slot) rows into det; return rows, splits."""
    _init(det, idx=idx, earth=earth, prior=prior)
    eps, seeds, night = _POOL["eps"], _POOL["seeds"], _POOL["night"]
    resume.mkdir(parents=True, exist_ok=True)
    done = {f.stem for f in resume.glob("*.npz")}
    todo = []  # (seed product of the part, i, j, k, n, key); a pair saved whole needs no parts
    for i, j in combinations(range(len(eps)), 2):
        size, pair = len(seeds[i]) * len(seeds[j]), f"{eps[i]}-{eps[j]}"
        n = max(1, -(-size // PART))
        if night[i] != night[j] and pair not in done:
            todo += [(size / n, i, j, k, n, key) for k in range(n) if (key := f"{pair}-{k + 1}of{n}") not in done]
    todo.sort(reverse=True)  # heaviest first, so the pool does not idle behind one long part at the end
    print(f"⏩ {len(done)} parts resumed from {resume}, {len(todo)} to link", flush=True)
    with ProcessPoolExecutor(workers, initializer=_worker, initargs=(det, idx, earth, prior)) as pool:
        jobs = {pool.submit(_pair_job, i, j, k, n): key for _, i, j, k, n, key in todo}
        for job in as_completed(jobs):
            key = jobs.pop(job)  # a kept future holds its rows: 24 GB over one season of a full cell
            rows, skip, msg = job.result()
            print(msg, flush=True)
            with (resume / f"{key}.part").open("wb") as fh:  # renamed whole, so a kill leaves no half file
                _save(fh, {"rows": rows, "split": np.array(json.dumps(skip))}.items())
            (resume / f"{key}.part").replace(resume / f"{key}.npz")
    found, split = 0, []
    for f in sorted(resume.glob("*.npz")):
        with np.load(f) as z:
            found += len(z["rows"])
            if (skip := json.loads(str(z["split"]))) is not None:
                split.append(skip)
    return found, split  # rows the parts hold; a tracklet two parts both find counts twice (0.03% on one season)


def _pack(path: Path, *, cols: dict, pairs: dict[int, Path]) -> None:
    tmp = path.with_suffix(".part")
    _save(tmp, itertools.chain(cols.items(), _linked(pairs)))
    tmp.replace(path)


def _linked(pairs: dict[int, Path]) -> Iterator[tuple[str, np.ndarray]]:
    for s, folder in pairs.items():
        for f in sorted(folder.glob("*.npz")):
            with np.load(f) as z:
                yield f"rows-s{s}-{f.stem}", z["rows"]


# np.savez_compressed holds every array at once and is fixed at level 6; np.load reads this the same.
def _save(to: Path | BinaryIO, arrays: Iterable[tuple[str, np.ndarray]]) -> None:
    with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED, compresslevel=DEFLATE) as zf:
        for k, v in arrays:
            with zf.open(f"{k}.npy", "w", force_zip64=True) as fh:
                np.save(fh, v)


def link_band(
    det: dict, *, prior: Prior, earth: Earth, scratch: Path, name: str, cols: tuple[str, ...], extra: dict,
    only: int | None, workers: int = WORKERS,
) -> list[dict]:  # fmt: skip
    """Link every season (or only one) of one band into scratch/name.npz, with the peaks' cols; return its counts."""
    eps = np.unique(det["epoch"])
    tmed = np.array([np.median(det["mjd"][det["epoch"] == e]) for e in eps])
    scratch.mkdir(parents=True, exist_ok=True)
    counts, peaks, pairs = [], [np.zeros(0, int)], {}
    for s, group in enumerate(seasons(tmed)):
        if only is not None and s != only:
            continue
        t0 = time.time()
        idx = np.flatnonzero(np.isin(det["epoch"], eps[group]))
        found, split = 0, []
        if len(group) >= prior.min_nights:
            pairs[s] = scratch / f"{name}-s{s}-pairs"
            found, split = link_season(det, idx=idx, earth=earth, prior=prior, resume=pairs[s], workers=workers)
            peaks.append(idx)
        counts.append({"season": s, "epochs": len(group), "peaks": len(idx), "tracklets": found,
                       "batched": split, "seconds": round(time.time() - t0, 1)})  # fmt: skip
        print(f"band {prior.d_range} season {s}: {len(group)} epochs, {len(idx)} peaks, {found} tracklets, "
              f"{len(split)} pairs batched, {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    peak = np.unique(np.concatenate(peaks))
    _pack(scratch / f"{name}.npz", cols={"peak": peak} | {k: det[k][peak] for k in cols} | extra, pairs=pairs)
    for s in range(len(seasons(tmed))):
        shutil.rmtree(scratch / f"{name}-s{s}-pairs", ignore_errors=True)
    return counts
