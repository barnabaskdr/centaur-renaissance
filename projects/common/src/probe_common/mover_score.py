"""Score tracklet files against a plant truth (mover_grid's truth.npz): a body-season is findable on enough distinct
nights findable, and recovered when a tracklet has all but one member within MATCH of the body. Reports recovery by
distance decade, kind and the below-findable S/N curve, against mover_injection's per_bin_min and recovery_bar."""

import itertools
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

from probe_common.mover_grid import KINDS
from probe_common.mover_link import ARCSEC, seasons

DECADES = (30.0, 100.0, 1000.0, 2000.0)  # au edges of the report's distance bins
MATCH = 2.0  # arcsec a tracklet member may sit from its plant's true position


def owned(path: Path, *, truth: dict) -> set[tuple[int, int]]:
    """Return the (body, season) pairs a tracklets file recovers: all but one member on that body's track."""
    z = np.load(path)
    if "tracklet" in z.files:  # a file from before tracklets.py packed its parts
        return _owned(t=z["tracklet"], season=z["season"], mjd=z["mjd"], ra=z["ra"], dec=z["dec"], truth=truth)
    peak, got = z["peak"], set()
    cols = {k: z[k] for k in ("mjd", "ra", "dec")}
    for key in (k for k in z.files if k.startswith("rows-s")):  # parts hold whole tracklets, so each scores alone
        rows = z[key]
        full = rows >= 0
        m = np.searchsorted(peak, rows[full])
        got |= _owned(t=np.repeat(np.arange(len(rows)), full.sum(1)), season=np.full(len(rows), int(key[6:].split("-")[0])),
                      truth=truth, **{k: v[m] for k, v in cols.items()})  # fmt: skip
    return got


def _owned(
    *, t: np.ndarray, season: np.ndarray, mjd: np.ndarray, ra: np.ndarray, dec: np.ndarray, truth: dict
) -> set[tuple[int, int]]:
    nt = len(season)
    i = np.searchsorted(truth["mjd"], mjd)
    ra, dec = np.radians(ra), np.radians(dec)
    u = np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    nf = truth["v"].size
    row, body = [np.zeros(0, int)], [np.zeros(0, int)]
    for night in np.unique(i):
        sel = np.flatnonzero(i == night)
        fr, fd = np.radians(truth["ra"][night]), np.radians(truth["dec"][night])
        fu = np.c_[np.cos(fd) * np.cos(fr), np.cos(fd) * np.sin(fr), np.sin(fd)]
        seen = np.flatnonzero(np.isfinite(fu).all(1))  # a detection-list truth knows a body only where it was seen
        for b, rows in zip(seen, KDTree(u[sel]).query_ball_point(fu[seen], r=MATCH / ARCSEC), strict=True):
            row.append(sel[np.asarray(rows, int)])
            body.append(np.full(len(rows), b))
    key, hits = np.unique(t[np.concatenate(row)] * nf + np.concatenate(body), return_counts=True)
    tr, fk = key // nf, key % nf
    own = hits >= np.maximum(3, np.bincount(t, minlength=nt)[tr] - 1)
    return set(zip(fk[own].tolist(), season[tr[own]].tolist(), strict=True))


def report(truth: dict, *, files: list[Path], nights: int, night: np.ndarray, k: dict) -> dict:
    """Score findable body-seasons against the union of files, confused-only and fainter ones apart; night per row."""
    groups = seasons(truth["mjd"])

    def count(mask: np.ndarray, idx: np.ndarray, b: int) -> int:
        return len(np.unique(night[idx][mask[idx, b]]))

    def best(idx: np.ndarray, *, b: int) -> float:
        top = [truth["snr"][idx][night[idx] == d, b].max() for d in np.unique(night[idx])]
        return float(sorted(top)[-nights]) if len(top) >= nights else 0.0

    need, apart, faint = [], [], []
    either = truth["findable"] | truth["confused"]
    for s, idx in enumerate(groups):
        for b in np.flatnonzero(truth["d"] >= DECADES[0]).tolist():  # nearer bodies sit outside every band
            if count(truth["findable"], idx, b) >= nights:
                need.append((b, s))
            elif count(either, idx, b) >= nights:
                apart.append((b, s))
            elif (snr := best(idx, b=b)) > 0:
                faint.append((b, s, snr))
    got = {f.name: owned(f, truth=truth) for f in files}
    union = set().union(*got.values())
    rows, total, recovered = [], 0, 0
    for lo, hi in itertools.pairwise(DECADES):
        mine = [(b, s) for b, s in need if lo <= truth["d"][b] < hi or hi == DECADES[-1] <= truth["d"][b]]
        hit = sum(p in union for p in mine)
        bodies = len({b for b, _ in mine})
        total, recovered = total + len(mine), recovered + hit
        rows.append({"au": [lo, hi], "findable": len(mine), "bodies": bodies, "recovered": hit,
                     "by_file": {n: sum(p in g for p in mine) for n, g in got.items()},
                     "thin": bodies < k["per_bin_min"]})  # fmt: skip
    kinds = {name: [sum(int(truth["kind"][b] == j) for b, _ in need),
                    sum(int(truth["kind"][b] == j and (b, s) in union) for b, s in need)]
             for j, name in enumerate(KINDS)}  # fmt: skip
    curve = {f"{lo:g}-{hi:g}": [sum(lo <= x < hi for *_, x in faint), sum(lo <= x < hi and (b, s) in union
                                                                          for b, s, x in faint)]
             for lo, hi in itertools.pairwise(k["curve_snr"])}  # fmt: skip
    share = recovered / total if total else float("nan")
    missed = sorted(p for p in need if p not in union)
    passed = bool(total) and share >= k["recovery_bar"] and not any(r["thin"] for r in rows)
    return {"bins": rows, "share": share, "pass": passed, "by_kind": kinds,
            "confused_only": [len(apart), sum(p in union for p in apart)], "below_findable_snr": curve,
            "missed": [{"body": int(b), "season": int(s), "d": float(truth["d"][b]), "e": float(truth["e"][b]),
                        "inc": float(truth["inc"][b]), "v": float(truth["v"][b]), "rate": float(truth["rate"][b]),
                        "kind": KINDS[int(truth["kind"][b])]} for b, s in missed]}  # fmt: skip
