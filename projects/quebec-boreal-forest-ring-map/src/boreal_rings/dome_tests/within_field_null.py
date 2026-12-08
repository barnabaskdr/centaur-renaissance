"""Is the dome a property of the rings or of their field's ground? Each ring in a field of two or more rings gets PER_RING
circles of its diameter at seeded random points inside the field's hull of ring centres buffered by BUFFER_M, clear of
every ring, profiled on HRDEM as the rings are. Rule and line: docs/cause.md's freeze of 2026-12-08. Run from the data
folder: uv run python -m boreal_rings.dome_tests.within_field_null"""

import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from shapely import MultiPoint, contains_xy

from boreal_rings.cause_tests import annular_trough_profiles as trough
from boreal_rings.dome_tests.field_blocked_dome_shape import LINK_KM, _fields
from boreal_rings.ring_set.ring_control_circles import CLEAR, dist_m, rings

PER_RING, BUFFER_M, TRIES, SEED, BOOT, Q = 3, 500.0, 5000, 20261213, 10_000, 95
NULL_SHARE = 0.05  # share of rings above the null's Q-th percentile if rings were null circles
OUT = "results/within-field-null.csv"
M_PER_DEG = 111_200


def _xy(lat: float, *, lon: float, lat0: float) -> tuple[float, float]:
    return lon * M_PER_DEG * np.cos(np.radians(lat0)), lat * M_PER_DEG


def _circles(field: dict[str, int], *, where: dict[str, dict]) -> list[dict]:
    every, rng, out = rings(), np.random.default_rng(SEED), []
    for f in sorted(set(field.values())):
        ids = [i for i in sorted(field, key=int) if field[i] == f]
        if len(ids) < 2:
            continue
        lat0 = float(np.mean([where[i]["lat"] for i in ids]))
        hull = MultiPoint([_xy(where[i]["lat"], lon=where[i]["lon"], lat0=lat0) for i in ids]).convex_hull
        zone = hull.buffer(BUFFER_M)
        x0, y0, x1, y1 = zone.bounds
        for i in ids:
            d, made = where[i]["d"], 0
            for _ in range(TRIES):
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
                if not contains_xy(zone, x, y):
                    continue
                c = {"lat": y / M_PER_DEG, "lon": x / (M_PER_DEG * np.cos(np.radians(lat0))), "d": d}
                if all(dist_m(c, b=r) > CLEAR * (d + r["d"]) / 2 for r in every):
                    out.append(c | {"kind": "null", "ring": i, "field": f})
                    made += 1
                    if made == PER_RING:
                        break
    return out


def main() -> None:
    """Profile the null circles once (online), then print the field-blocked ring-minus-null dome against the line."""
    prof = list(csv.DictReader(open("data/trough.csv")))
    rs = [r for r in prof if r["kind"] == "ring"]
    where = {r["ring"]: {"lat": float(r["lat"]), "lon": float(r["lon"]), "d": float(r["d"])} for r in rs}
    ids = sorted(where, key=int)
    lat, lon = np.array([where[i]["lat"] for i in ids]), np.array([where[i]["lon"] for i in ids])
    field = dict(zip(ids, _fields(lat, lon=lon, km=LINK_KM).tolist(), strict=True))
    if not os.path.exists(OUT):
        cs, urls = _circles(field, where=where), trough._items()
        with ThreadPoolExecutor(16) as ex:
            ps = list(ex.map(lambda c: trough._profile(c, urls=urls), cs))
        with open(OUT, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["ring", "field", "lat", "lon", "d", "dome"])
            w.writeheader()
            for c, p in zip(cs, ps, strict=True):
                dome = float(p[0] - p[-1]) if p is not None else float("nan")
                w.writerow({k: c[k] for k in ("ring", "field", "lat", "lon", "d")} | {"dome": dome})
    null = [r for r in csv.DictReader(open(OUT)) if np.isfinite(float(r["dome"]))]
    multi = sorted({int(r["field"]) for r in null})
    rd = {f: np.array([float(r["b0.00"]) - float(r["b1.95"]) for r in rs if field[r["ring"]] == f]) for f in multi}
    rd = {f: v[np.isfinite(v)] for f, v in rd.items()}
    nd = {f: np.array([float(r["dome"]) for r in null if int(r["field"]) == f]) for f in multi}

    def stat(pick: np.ndarray) -> tuple[float, float]:
        a = np.concatenate([rd[multi[k]] for k in pick])
        b = np.concatenate([nd[multi[k]] for k in pick])
        return float(np.median(a) - np.median(b)), float(np.mean(a > np.percentile(b, Q)))

    est = stat(np.arange(len(multi)))
    draws = np.random.default_rng(SEED).integers(0, len(multi), (BOOT, len(multi)))
    b = np.array([stat(p) for p in draws])
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    n_r, n_n = sum(len(v) for v in rd.values()), sum(len(v) for v in nd.values())
    print(f"{len(multi)} fields of 2+ rings; {n_r} rings, {n_n} null circles with terrain")
    print(f"median dome: rings {np.median(np.concatenate(list(rd.values()))) * 100:+.1f} cm, "
          f"null {np.median(np.concatenate(list(nd.values()))) * 100:+.1f} cm")  # fmt: skip
    print(f"ring minus null median dome {est[0] * 100:+.1f} cm, field 95% {lo[0] * 100:+.1f} to {hi[0] * 100:+.1f}")
    print(f"rings above the null's {Q}th percentile {est[1]:.3f}, field 95% {lo[1]:.3f} to {hi[1]:.3f} "
          f"(no line; {NULL_SHARE} if rings were null circles)")  # fmt: skip
    ok = lo[0] > 0
    print(f"verdict: {'the dome is ring-level' if ok else 'the dome cannot be told from its field ground'}")


if __name__ == "__main__":
    main()
