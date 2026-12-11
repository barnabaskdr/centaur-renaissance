"""Do rings sit on mounds? The training rings' discs on Quebec's lidar hillshade, lit from the north-west: mean of the
half facing the light minus the half facing away, positive over a dome, against matched random circles in the same
view. The u000 field, where the idea came from, is outside this set. Rule and line: probe.md, freeze of 2026-11-21."""

import json
import math
import random

import numpy as np
from PIL import Image
from scipy.stats import mannwhitneyu

from boreal_rings.cause_tests import bare_earth_rim_signal as terrain
from boreal_rings.detectors import annulus_cnn_census as census

SEED, AZIMUTH = 20261121, 315  # light azimuth, degrees from north, read off the u000 rings' brighter side
P_BAR, AUC_BAR = 0.01, 0.60


def _tilt(img: np.ndarray, x: float, y: float, r: float) -> float | None:
    m = int(r) + 2
    x0, y0 = max(0, int(x) - m), max(0, int(y) - m)
    sub = img[y0 : int(y) + m, x0 : int(x) + m]
    yy, xx = np.mgrid[y0 : y0 + sub.shape[0], x0 : x0 + sub.shape[1]]
    t = math.radians(AZIMUTH)
    disc, side = np.hypot(xx - x, yy - y) < r, (xx - x) * math.sin(t) - (yy - y) * math.cos(t)
    lit, shade = sub[disc & (side > 0)], sub[disc & (side < 0)]
    if min(lit.size, shade.size) < 50 or (sub[disc] == 0).mean() > 0.1:
        return None
    return float(lit.mean() - shade.mean())


def _pos(v: list[float]) -> float:
    return sum(x > 0 for x in v) / len(v)


def main() -> None:
    """Print the rings' and controls' tilt, the share positive, AUC and P against the frozen line."""
    hosted, views, _ = terrain._training()
    late = {(r["lat"], r["lon"]) for r in json.load(open("data/ring-labels.json")) if r["dot"] not in views}
    hosted = [h for h in hosted if (h["lat"], h["lon"]) not in late]  # rounds one and two only: the pre-test's set
    rng = random.Random(SEED)
    cache: dict[str, np.ndarray] = {}
    ring, ctrl = [], []
    for h in hosted:
        img = cache.setdefault(h["dot"], np.asarray(Image.open(terrain.OUT / f"{h['dot']}.png").convert("L"), float))
        r = max(14.0, h["diameter_m"] / 2 / census.PX_M)
        if (c := _tilt(img, *h["px"], r=r)) is None:
            continue
        ring.append(c)
        centres = [o["px"] for o in hosted if o["dot"] == h["dot"]]
        got = 0
        while got < terrain.CONTROLS:
            x, y = rng.uniform(r, census.N - r), rng.uniform(r, census.N - r)
            if all(math.hypot(x - cx, y - cy) > terrain.CLEAR_PX * 2 * r for cx, cy in centres):
                if (c := _tilt(img, x, y, r=r)) is not None:
                    ctrl.append(c)
                    got += 1
    u, p = mannwhitneyu(ring, ctrl, alternative="greater")
    auc = u / (len(ring) * len(ctrl))
    print(f"rings {len(ring)}, controls {len(ctrl)}; positive tilt rings {_pos(ring):.2f}, controls {_pos(ctrl):.2f}; "
          f"median tilt rings {np.median(ring):.2f}, controls {np.median(ctrl):.2f}")  # fmt: skip
    print(f"AUC {auc:.3f}, P {p:.2g}, mound signal {p < P_BAR and auc >= AUC_BAR}")


if __name__ == "__main__":
    main()
