"""Does bare-earth lidar terrain carry a ring signal? At each training ring's labelled centre and radius, the rim band
of Quebec's lidar hillshade (as local relief, |hillshade - its blur|) against matched random circles in the same view,
with the canopy proxy as the positive control. Steps: fetch, profile. Rule and line: probe.md, freeze of 2026-11-20."""

import json
import math
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFilter
from scipy.stats import mannwhitneyu

from boreal_rings.detectors import annulus_cnn_census as census

SEED = 20261120
OUT = Path("data/terrain-ombre")
WMS = (
    "https://geoegl.msp.gouv.qc.ca/ws/mffpecofor.fcgi?service=WMS&version=1.3.0&request=GetMap&format=image/png"
    "&layers=lidar_ombre&styles=&crs=EPSG:4326&bbox={s},{w},{n},{e}&width={px}&height={px}"
)
CONTROLS, CLEAR_PX = 10, 1.2  # random circles per ring, kept this many radii clear of any labelled ring
P_BAR, AUC_BAR = 0.01, 0.65


def _training() -> tuple[list[dict], dict, list[str]]:
    views = census._views()
    sp = yaml.safe_load(open("data/split-r2.yaml"))["views"]
    rings = json.load(open("data/ring-labels.json"))
    dots = sorted(d for d in sp if not sp[d]["test"] and views[d]["verdict"] != "nodata")
    hosted = []
    for r in rings:
        hosts = [d for d in sp if census._pixel(views[d], lat=r["lat"], lon=r["lon"])]
        if hosts and not any(sp[d]["test"] for d in hosts):
            hosted += [
                r | {"dot": d, "px": census._pixel(views[d], lat=r["lat"], lon=r["lon"])} for d in hosts if d in dots
            ]
    return hosted, views, sorted({h["dot"] for h in hosted})


def _get(dot: str, *, v: dict) -> None:
    path = OUT / f"{dot}.png"
    if path.exists():
        return
    dl, dx = census.HALF_KM / 111.2, census.HALF_KM / (111.2 * math.cos(math.radians(v["lat"])))
    u = WMS.format(s=v["lat"] - dl, w=v["lon"] - dx, n=v["lat"] + dl, e=v["lon"] + dx, px=census.N)
    for attempt in range(3):
        try:
            data = urllib.request.urlopen(u, timeout=180).read()
            if data[:8] == b"\x89PNG\r\n\x1a\n":
                path.write_bytes(data)
                return
        except OSError:
            pass
        time.sleep(5 * (attempt + 1))
    raise OSError(f"hillshade for {dot} kept failing")


def fetch() -> None:
    """Fetch the hillshade of every view that hosts a training ring, at the canopy views' footprint and size."""
    OUT.mkdir(parents=True, exist_ok=True)
    _, views, dots = _training()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda d: _get(d, v=views[d]), dots))
    print(f"✅ hillshade views {len(dots)}")


def _relief(dot: str) -> np.ndarray:
    g = Image.open(OUT / f"{dot}.png").convert("L")
    a = np.asarray(g).astype(np.float32)
    return np.abs(a - np.asarray(g.filter(ImageFilter.GaussianBlur(8))).astype(np.float32))


def _contrast(img: np.ndarray, x: float, y: float, r: float, signed: bool) -> float | None:
    w = max(4.0, 0.08 * r)
    m = int(r + 3 * w) + 2
    x0, y0 = max(0, int(x) - m), max(0, int(y) - m)
    sub = img[y0 : int(y) + m, x0 : int(x) + m]
    yy, xx = np.mgrid[y0 : y0 + sub.shape[0], x0 : x0 + sub.shape[1]]
    d = np.hypot(xx - x, yy - y)
    bands = [
        sub[(d >= lo) & (d < hi)] for lo, hi in ((r - w, r + w), (r - 3 * w, r - 1.5 * w), (r + 1.5 * w, r + 3 * w))
    ]
    if min(b.size for b in bands) < 20:
        return None
    rim, inner, outer = (float(b.mean()) for b in bands)
    return min(inner, outer) - rim if signed else rim - (inner + outer) / 2


def profile() -> None:
    """Rim contrast at training rings against random circles, for hillshade relief and the canopy positive control."""
    hosted, _, _ = _training()
    rng = random.Random(SEED)
    for name, load, signed in (("canopy", census._img, True), ("hillshade", _relief, False)):
        cache: dict[str, np.ndarray] = {}
        ring, ctrl = [], []
        for h in hosted:
            img = cache.setdefault(h["dot"], load(h["dot"]))
            r = max(14.0, h["diameter_m"] / 2 / census.PX_M)
            if (c := _contrast(img, *h["px"], r=r, signed=signed)) is None:
                continue
            ring.append(c)
            centres = [o["px"] for o in hosted if o["dot"] == h["dot"]]
            got = 0
            while got < CONTROLS:
                x, y = rng.uniform(r, census.N - r), rng.uniform(r, census.N - r)
                if all(math.hypot(x - cx, y - cy) > CLEAR_PX * 2 * r for cx, cy in centres):
                    if (c := _contrast(img, x, y, r=r, signed=signed)) is not None:
                        ctrl.append(c)
                        got += 1
        u, p = mannwhitneyu(ring, ctrl, alternative="greater")
        auc = u / (len(ring) * len(ctrl))
        print(f"{name}: rings {len(ring)}, controls {len(ctrl)}, AUC {auc:.3f}, P {p:.2g}, "
              f"signal {p < P_BAR and auc >= AUC_BAR}")  # fmt: skip


if __name__ == "__main__":
    {"fetch": fetch, "profile": profile}[sys.argv[1]]()
