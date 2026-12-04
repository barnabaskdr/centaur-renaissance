"""The note's referee test of the dome: is it a ground-classification artifact of the canopy contrast that defines a
ring? Each of the 298 rings found by census.py's annulus filter is paired with PER_RING unlabelled annulus candidates of
its radius and nearest filter score, and both are profiled on HRDEM by referee.py's plane-detrended profile.
Usage: dome_matched.py (from the probe folder; reads HRDEM over the network; rule frozen in probe.md, 2026-12-02)."""

import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import KDTree
from scipy.stats import mannwhitneyu

from scripts import trough
from scripts.census import PX_M, _lonlat, _match, _views, _xy
from scripts.circles import CLEAR, dist_m, rings
from scripts.referee import _profile

SEED, PER_RING = 20261202, 3
INNER, OUTER = slice(0, 5), slice(14, 18)  # profile bins of 0.1 R: centre within 0.5 R, outside 1.4-1.8 R
P_MAX, SHARE = 0.01, 0.5
OUT = "results/dome-matched.json"


def _dome(p: np.ndarray | None) -> float:
    return float(np.nanmedian(p[INNER]) - np.nanmedian(p[OUTER])) if p is not None else float("nan")


def pairs() -> list[tuple[dict, list[dict]]]:
    """Each ring a candidate matches, with its PER_RING controls: same radius, nearest score, clear of every ring."""
    views = _views()
    rs = [r | {"m": _xy(r["lat"], r["lon"]), "diameter_m": r["d"]} for r in rings()]
    tree = KDTree(np.array([r["m"] for r in rs]))
    cands = [c for c in json.load(open("cands-all.json")) if c["dot"] in views]
    for c in cands:
        c["lat"], c["lon"] = _lonlat(views[c["dot"]], c["x"], c["y"])
        c["m"], c["d"] = _xy(c["lat"], c["lon"]), 2 * c["r"] * PX_M
    best: dict[int, dict] = {}
    free = []
    for c in cands:
        near = tree.query_ball_point(c["m"], 1000.0)
        hit = [j for j in near if _match(c, rs[j])]
        for j in hit:
            if j not in best or c["score"] > best[j]["score"]:
                best[j] = c
        if not hit and all(dist_m(c, rs[j]) > CLEAR * (c["d"] + rs[j]["d"]) / 2 for j in near):
            free.append(c)
    by_r: dict[float, list[dict]] = {}
    for c in free:
        by_r.setdefault(c["r"], []).append(c)
    for pool in by_r.values():
        pool.sort(key=lambda c: c["score"])
    rng, used, out = random.Random(SEED), set(), []
    for j in sorted(best):
        pool = [c for c in by_r[best[j]["r"]] if id(c) not in used]
        near = sorted(pool, key=lambda c: (abs(c["score"] - best[j]["score"]), rng.random()))[:PER_RING]
        used |= {id(c) for c in near}
        out.append((rs[j] | {"score": best[j]["score"]}, near))
    return out


def main() -> None:
    """Profile the matched rings and controls, print the domes and the frozen verdict, and write them to OUT."""
    ps = pairs()
    urls = trough._items()
    circles = [r for r, _ in ps] + [c for _, cs in ps for c in cs]
    with ThreadPoolExecutor(16) as ex:
        domes = [_dome(p) for p in ex.map(lambda c: _profile(c, urls), circles)]
    ring, ctrl = np.array(domes[: len(ps)]), np.array(domes[len(ps) :])
    ring, ctrl = ring[np.isfinite(ring)], ctrl[np.isfinite(ctrl)]
    p = float(mannwhitneyu(ring, ctrl, alternative="greater").pvalue)
    mr, mc = float(np.median(ring)), float(np.median(ctrl))
    gap = np.median([abs(c["score"] - r["score"]) / r["score"] for r, cs in ps for c in cs])
    print(f"{len(ps)} rings matched; profiled {len(ring)} rings, {len(ctrl)} controls; median score gap {gap:.1%}")
    print(f"median dome: rings {mr * 100:+.0f} cm, score-matched controls {mc * 100:+.0f} cm; one-sided P {p:.2g}")
    print(f"dome is not a canopy-contrast artifact (P < {P_MAX}, controls below {SHARE} of rings): "
          f"{p < P_MAX and mc < SHARE * mr}")  # fmt: skip
    json.dump({"ring": ring.tolist(), "control": ctrl.tolist(), "p": p}, open(OUT, "w"))


if __name__ == "__main__":
    main()
