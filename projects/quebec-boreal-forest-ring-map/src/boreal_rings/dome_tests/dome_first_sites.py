"""Dome-first sites: seeded windows on Quebec's 1 m HRDEM terrain in Abitibi, clear of every place shown before, scanned
for domes (centre disc 0.5 R above the 1.4-1.8 R annulus by DOME_M) by terrain alone, each paired with a flat site of
the same R in the same window. Rule and line: docs/cause.md's dome-first freeze of 2026-12-08. Run from the data
folder: uv run python -m boreal_rings.dome_tests.dome_first_sites (writes results/dome-first/sites.csv)."""

import csv
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyproj import Transformer
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve
from shapely import STRtree, points
from shapely.geometry import shape

from boreal_rings.cause_tests import annular_trough_profiles as trough
from boreal_rings.ring_set.ring_control_circles import M_LAT, m_lon
from boreal_rings.views.random_replica_views import AWAY_M, shown

BOX = (48.0, 50.3, -79.52, -77.5)  # lat, lat, lon, lon: Quebec's Abitibi lidar, the 298 rings' region and beyond
CLEAR_M, APART_M = 3_000.0, 6_000.0  # from every earlier shown place (12.5 km from cluster sites); between windows
HALF_M, EDGE_M, CELL = 1_200.0, 400.0, 5  # window half-width; no site centre nearer the edge; DTM block size in m
RADII = (50.0, 75.0, 110.0, 155.0)  # m: the 298 rings' 5th to 95th percentile diameters are 100 to 310 m
DOME_M, NEAR_M, FLAT_M = 0.40, 0.20, 0.05  # dome: the rings' median; flats stay 2 R from any NEAR_M dome
PER_WINDOW, N_PAIRS, MAX_WINDOWS = 2, 250, 1_500
# Valid share inside 1.8 R; share of hydro-flattened cells (lidar DTMs set lakes flat).
MIN_VALID, MAX_WATER = 0.90, 0.02
SEED = 20261214
OUT = "results/dome-first/sites.csv"
TO = Transformer.from_crs(4326, 3979, always_xy=True)
BACK = Transformer.from_crs(3979, 4326, always_xy=True)


def _windows() -> list[tuple[float, float]]:
    polys = [shape(f["geometry"]) for f in json.load(open("data/lidar-index.geojson"))["features"]]
    tree, near = STRtree(polys), np.array(shown())
    near[:, 2] += CLEAR_M - AWAY_M
    rng = np.random.default_rng(seed=SEED)
    s0, s1 = math.sin(math.radians(BOX[0])), math.sin(math.radians(BOX[1]))
    out: list[tuple[float, float]] = []
    for _ in range(1_000_000):
        if len(out) == MAX_WINDOWS:
            break
        lat = math.degrees(math.asin(rng.uniform(s0, s1)))
        lon = float(rng.uniform(BOX[2], BOX[3]))
        if (np.hypot((near[:, 0] - lat) * M_LAT, (near[:, 1] - lon) * m_lon(lat)) < near[:, 2] + HALF_M).any():
            continue
        if any(math.hypot((a - lat) * M_LAT, (b - lon) * m_lon(lat)) < APART_M for a, b in out):
            continue
        if len(tree.query(points(lon, lat), predicate="intersects")):
            out.append((lat, lon))
    return out


# 1 m DTM over the window from the first Quebec HRDEM project holding it with MIN_VALID cover, in EPSG:3979.
def _dtm(lat: float, *, lon: float, urls: list) -> tuple[np.ndarray, float, float] | None:
    x, y = TO.transform(lon, lat)
    for u, b in urls:
        if not (b.left < x - HALF_M and x + HALF_M < b.right and b.bottom < y - HALF_M and y + HALF_M < b.top):
            continue
        ds = trough._open(u)
        w = from_bounds(x - HALF_M, y - HALF_M, x + HALF_M, y + HALF_M, ds.transform).round_offsets().round_lengths()
        z = ds.read(1, window=w, masked=True).astype(float).filled(np.nan)
        if np.isfinite(z).mean() >= MIN_VALID:
            return z[: int(2 * HALF_M), : int(2 * HALF_M)], x - HALF_M, y + HALF_M
    return None


def _disc(r_px: float, *, inner: float = 0.0) -> np.ndarray:
    n = int(math.ceil(r_px))
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
    d = np.hypot(xx, yy)
    return ((d <= r_px) & (d >= inner)).astype(float)


def _mean(z0: np.ndarray, *, ok: np.ndarray, k: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return fftconvolve(z0, k, mode="same") / fftconvolve(ok, k, mode="same")


# Up to PER_WINDOW pairs: dome row, col, R, dome; flat row, col, flat dome (in CELL m pixels).
def _scan(z1: np.ndarray, *, rng: np.random.Generator) -> list[tuple[int, int, float, float, int, int, float]]:
    n = z1.shape[0] // CELL
    blocks = z1[: n * CELL, : n * CELL].reshape(n, CELL, n, CELL)
    z = np.nanmean(blocks, axis=(1, 3))
    level = (np.nanmax(blocks, axis=(1, 3)) - np.nanmin(blocks, axis=(1, 3)) == 0).astype(float)  # one exact height
    ok = np.isfinite(z).astype(float)
    z0 = np.where(ok > 0, z, 0.0)
    dome, valid = {}, {}
    for r in RADII:
        p = r / CELL
        dome[r] = _mean(z0, ok=ok, k=_disc(0.5 * p)) - _mean(z0, ok=ok, k=_disc(1.8 * p, inner=1.4 * p))
        k = _disc(1.8 * p)
        cover, wet = (fftconvolve(m, k, mode="same") / k.sum() for m in (ok, level))
        valid[r] = (cover >= MIN_VALID) & (wet <= MAX_WATER)
    e = int(EDGE_M / CELL)
    inner = np.zeros_like(ok, dtype=bool)
    inner[e:-e, e:-e] = True
    stack = np.stack([np.where(valid[r] & inner, dome[r], np.nan) for r in RADII])
    best = np.nanmax(np.where(np.isnan(stack), -np.inf, stack), axis=0)
    arg = np.argmax(np.where(np.isnan(stack), -np.inf, stack), axis=0)
    domes: list[tuple[int, int, float]] = []
    for i in np.argsort(-best, axis=None):
        row, col = divmod(int(i), n)
        if best[row, col] < DOME_M or len(domes) == PER_WINDOW:
            break
        r = RADII[arg[row, col]]
        if any(math.hypot(row - a, col - b) * CELL < 1.8 * (r + rb) for a, b, rb in domes):
            continue
        domes.append((row, col, r))
    far = distance_transform_edt(best < NEAR_M) * CELL
    pairs, taken = [], [(a, b, rb) for a, b, rb in domes]
    for row, col, r in domes:
        flat = valid[r] & inner & (np.abs(dome[r]) <= FLAT_M) & (far >= 2 * r)
        cand = np.flatnonzero(flat)
        for j in rng.permutation(cand)[:50]:
            fr, fc = divmod(int(j), n)
            if any(math.hypot(fr - a, fc - b) * CELL < 1.8 * (r + rb) for a, b, rb in taken):
                continue
            taken.append((fr, fc, r))
            pairs.append((row, col, r, float(dome[r][row, col]), fr, fc, float(dome[r][fr, fc])))
            break
    return pairs


def main() -> None:
    """Scan windows in draw order until N_PAIRS dome-flat pairs and write them with their window."""
    urls = [(u, b) for u, b in trough._items() if u.rsplit("/", 1)[-1].startswith("QC-")]
    wins = _windows()
    print(f"{len(wins)} windows drawn")
    rows: list[list] = []
    with ThreadPoolExecutor(8) as ex:
        for k0 in range(0, len(wins), 16):
            batch = wins[k0 : k0 + 16]
            dtms = list(ex.map(lambda w: _dtm(w[0], lon=w[1], urls=urls), batch))
            for k, (_w, got) in enumerate(zip(batch, dtms, strict=True), start=k0):
                if got is None:
                    continue
                z1, x0, y0 = got
                rng = np.random.default_rng([SEED, k])
                for row, col, r, dm, fr, fc, fd in _scan(z1, rng=rng):
                    for kind, rr, cc, d in (("dome", row, col, dm), ("flat", fr, fc, fd)):
                        lon, lat = BACK.transform(x0 + (cc + 0.5) * CELL, y0 - (rr + 0.5) * CELL)
                        rows.append([k, len(rows) // 2, kind, round(lat, 6), round(lon, 6), r, round(d, 3)])
            print(f"windows {min(k0 + 16, len(wins))}, pairs {len(rows) // 2}", flush=True)
            if len(rows) // 2 >= N_PAIRS:
                break
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "pair", "kind", "lat", "lon", "r_m", "dome_m"])
        w.writerows([r for r in rows if r[1] < N_PAIRS])
    print(f"✅ {min(len(rows) // 2, N_PAIRS)} pairs in {len({r[0] for r in rows if r[1] < N_PAIRS})} windows → {OUT}")


if __name__ == "__main__":
    main()
