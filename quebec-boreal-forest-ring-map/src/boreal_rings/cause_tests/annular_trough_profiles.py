"""Is each ring an annular trough, as Giroux et al. (2001) levelled at seven Abitibi circles? Radial profiles of NRCan's
1 m lidar DTM (HRDEM) around the 298 rings and their controls; depth = min(median within 0.5 R, median over 1.4–1.8 R)
minus the lowest 0.05 R annulus mean over 0.7–1.3 R. Rule and line: probe.md's freeze of 2026-11-24. Run from the probe
folder: uv run python -m boreal_rings.cause_tests.annular_trough_profiles"""

import csv
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import rasterio.io
from pyproj import Transformer
from rasterio.coords import BoundingBox
from rasterio.windows import from_bounds
from scipy.stats import mannwhitneyu

from boreal_rings.ring_set.ring_control_circles import controls, rings

P_BAR, AUC_BAR, MAX_NODATA = 0.01, 0.60, 0.10
BINS = np.arange(0.0, 2.0001, 0.05)  # radial bins in units of R, for the profile and the rim search
OUT = "data/trough.csv"
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                  GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")  # fmt: skip


# DTM URLs and bounds of the HRDEM projects over the ring belt, Quebec's 2021 survey first.
def _items() -> list[tuple[str, BoundingBox]]:
    fs = json.load(open("data/hrdem-stac.json"))["features"]
    fs.sort(key=lambda f: (not f["id"].startswith("QC-600021"), not f["id"].startswith("QC"), f["id"]))
    out = []
    for f in fs:
        with rasterio.open("/vsicurl/" + f["assets"]["dtm"]["href"]) as ds:
            if not ds.crs.to_epsg() == 3979:
                raise ValueError(f["id"])
            out.append((f["assets"]["dtm"]["href"], ds.bounds))
    return out


TO = Transformer.from_crs(4326, 3979, always_xy=True)
_LOCAL = threading.local()


# One open dataset per thread and project: reopening a 47 GB COG refetches its tile index every time.
def _open(u: str) -> rasterio.io.DatasetReader:
    cache = _LOCAL.__dict__.setdefault("ds", {})
    if u not in cache:
        cache[u] = rasterio.open("/vsicurl/" + u)
    return cache[u]


# Mean height in each radial bin out to 2 R, from the first project with under 10% nodata inside 1.8 R.
def _profile(c: dict, *, urls: list[tuple[str, BoundingBox]]) -> np.ndarray | None:
    x, y = TO.transform(c["lon"], c["lat"])
    r = c["d"] / 2
    for u, b in urls:
        if not (b.left < x - 2 * r and x + 2 * r < b.right and b.bottom < y - 2 * r and y + 2 * r < b.top):
            continue
        ds = _open(u)
        w = from_bounds(x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r, ds.transform).round_offsets().round_lengths()
        z = ds.read(1, window=w, masked=True).astype(float).filled(np.nan)
        t = ds.window_transform(w)
        yy, xx = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
        px, py = t * (xx + 0.5, yy + 0.5)
        rr = np.hypot(px - x, py - y) / r
        if np.isnan(z[rr < 1.8]).mean() > MAX_NODATA:
            continue
        k = np.digitize(rr, BINS) - 1
        prof = np.array([np.nanmean(z[k == i]) if np.any(k == i) else np.nan for i in range(len(BINS) - 1)])
        prof[0] = np.nanmedian(z[rr < 0.5])  # bin 0 carries the interior median, used by _depth
        prof[-1] = np.nanmedian(z[(rr >= 1.4) & (rr < 1.8)])  # last bin carries the outside median
        return prof
    return None


def _depth(p: np.ndarray) -> float:
    rim = np.nanmin(p[14:26])  # bins 0.70–1.30 R
    return float(min(p[0], p[-1]) - rim)


def main() -> None:
    """Profile every ring and control, write data/trough.csv and print the test against the frozen line."""
    rs = rings()
    cs = controls(rs)
    urls = _items()
    circles = [dict(r, kind="ring", ring=i) for i, r in enumerate(rs)] + [dict(c, kind="control") for c in cs]
    with ThreadPoolExecutor(16) as ex:
        profs = list(ex.map(lambda c: _profile(c, urls=urls), circles))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "ring", "lat", "lon", "d", "depth_m", *[f"b{b:.2f}" for b in BINS[:-1]]])
        for c, p in zip(circles, profs, strict=True):
            if p is not None:
                w.writerow([c["kind"], c["ring"], c["lat"], c["lon"], c["d"], f"{_depth(p):.3f}", *np.round(p, 3)])
    ring = [_depth(p) for c, p in zip(circles, profs, strict=True) if p is not None and c["kind"] == "ring"]
    ctrl = [_depth(p) for c, p in zip(circles, profs, strict=True) if p is not None and c["kind"] == "control"]
    u, pv = mannwhitneyu(ring, ctrl, alternative="greater")
    auc = u / (len(ring) * len(ctrl))
    print(f"rings {len(ring)} of {len(rs)}, controls {len(ctrl)} of {len(cs)}")
    deep_r, deep_c = np.mean(np.array(ring) > 0.1), np.mean(np.array(ctrl) > 0.1)
    print(f"median depth rings {np.median(ring) * 100:.1f} cm, controls {np.median(ctrl) * 100:.1f} cm; "
          f"share > 10 cm rings {deep_r:.2f}, controls {deep_c:.2f}")  # fmt: skip
    print(f"AUC {auc:.3f}, one-sided P {pv:.2g}: {'PASS' if pv < P_BAR and auc >= AUC_BAR else 'FAIL'}")


if __name__ == "__main__":
    main()
