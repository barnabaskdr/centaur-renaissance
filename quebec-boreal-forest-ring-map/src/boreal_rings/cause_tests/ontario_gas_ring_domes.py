"""Dome check at the Ontario rings drilled for gas (the deep plan's milestone 2): each ring's and its 10 seeded control
circles' centre height above a plane fit at 2-4 radii, and rim trough depth, on Ontario's 0.5 m lidar DTM exported at
1 m. Rule and line: docs/cause.md's freeze of 2026-12-03. Run from the probe folder:
uv run python -m boreal_rings.cause_tests.ontario_gas_ring_domes"""

import math
import os
import time

import numpy as np
import rasterio
from httpx import Client
from pyproj import Transformer

from boreal_rings.ring_set.ring_control_circles import controls

URL = "https://ws.geoservices.lrc.gov.on.ca/arcgis5/rest/services/Elevation/FRI_DTM_SPL/ImageServer/exportImage"
CACHE = "data/gas-rings"
FAR, PLANE = 4.0, (2.0, 4.0)  # profile reach and plane annulus in radii, as cold_read_checks.py profile
# Brauneder 2012 (MSc, Ottawa), centres read off the UTM 17N ticks of Figs. 1, 4 and 6 (about ±100 m).
RINGS = (
    {"name": "Bean", "gas": "CH4, flammable in the 5 central wells", "lat": 50.0652, "lon": -83.8775, "d": 430},
    {"name": "Thorn North", "gas": "H2S in nearly all inner wells", "lat": 48.7743, "lon": -81.6706, "d": 560},
    {"name": "Fig. 1 ring by Bean", "gas": "not reported", "lat": 50.0750, "lon": -83.9015, "d": 550},
    {"name": "Fig. 1 ring east", "gas": "not reported", "lat": 49.4925, "lon": -80.0914, "d": 150},
)  # fmt: skip
TO = Transformer.from_crs(4326, 3857, always_xy=True)


# Heights on a 1 m ground grid centred on the circle; the service exports only in Web Mercator.
def _dtm(c: dict, *, key: str, client: Client) -> tuple[np.ndarray, float, float]:
    path = f"{CACHE}/{key}.tif"
    k = 1 / math.cos(math.radians(c["lat"]))  # Mercator metres per ground metre
    half = FAR * c["d"] / 2
    x, y = TO.transform(c["lon"], c["lat"])
    if not os.path.exists(path):
        n = int(2 * half)
        params = {"bbox": f"{x - half * k},{y - half * k},{x + half * k},{y + half * k}", "bboxSR": 3857,
                  "imageSR": 3857, "size": f"{n},{n}", "format": "tiff", "pixelType": "F32", "noData": -9999,
                  "interpolation": "RSP_BilinearInterpolation", "f": "image"}  # fmt: skip
        r = client.get(URL, params=params)
        r.raise_for_status()
        if not r.content.startswith((b"II*\x00", b"MM\x00*")):
            raise SystemExit(f"{key}: not a TIFF ({r.content[:80]!r})")
        with open(path, "wb") as f:
            f.write(r.content)
        time.sleep(0.5)
    with rasterio.open(path) as ds:
        z = ds.read(1).astype(float)
        nodata = ds.nodata
    if nodata is not None:
        z[z == nodata] = np.nan
    z[z < -1000] = np.nan
    return z, half, c["d"] / 2


def measure(z: np.ndarray, half: float, r: float) -> tuple[float, float, float]:
    """Return centre height above the 2-4 R plane, rim trough depth and the nodata share inside 4 R, in metres."""
    n = z.shape[0]
    g = (np.arange(n) + 0.5) / n * 2 * half - half
    px, py = np.meshgrid(g, -g)
    rr = np.hypot(px, py) / r
    ann = (rr >= PLANE[0]) & (rr < PLANE[1]) & np.isfinite(z)
    a = np.column_stack([np.ones(ann.sum()), px[ann] / r, py[ann] / r])
    coef = np.linalg.lstsq(a, z[ann], rcond=None)[0]
    res = z - (coef[0] + coef[1] * px / r + coef[2] * py / r)
    centre = float(np.nanmedian(res[rr < 0.5]))
    outside = float(np.nanmedian(res[(rr >= 1.4) & (rr < 1.8)]))
    k = (rr // 0.05).astype(int)
    rim = np.nanmin([np.nanmean(res[k == i]) for i in range(14, 26) if np.isfinite(res[k == i]).any()])
    return centre, float(min(centre, outside) - rim), float(np.isnan(z[rr < FAR]).mean())


def main() -> None:
    """Fetch and measure each ring and its controls, and print the ring against its controls."""
    os.makedirs(CACHE, exist_ok=True)
    rs = [dict(r) for r in RINGS]
    cs = controls(rs)
    with Client(timeout=120) as client:
        for i, ring in enumerate(rs):
            own = [c for c in cs if c["ring"] == i]
            z, half, r = _dtm(ring, key=f"r{i}", client=client)
            if np.isnan(z).mean() > 0.10:
                print(f"{ring['name']} ({ring['d']} m): no lidar ({np.isnan(z).mean():.2f} nodata), not measured")
                continue
            got = [measure(z, half, r)]
            got += [measure(*_dtm(c, key=f"r{i}c{j}", client=client)) for j, c in enumerate(own)]
            (h, t, gap), ctl = got[0], np.array([g for g in got[1:] if g[2] <= 0.10])
            print(f"{ring['name']} ({ring['d']} m; gas: {ring['gas']}): centre {h * 100:+.0f} cm, trough {t * 100:+.0f}"
                  f" cm, nodata {gap:.2f}; controls ({len(ctl)} of {len(own)} under 10% nodata) centre median"
                  f" {np.median(ctl[:, 0]) * 100:+.0f}, 90th pct {np.percentile(ctl[:, 0], 90) * 100:+.0f} cm;"
                  f" trough median {np.median(ctl[:, 1]) * 100:+.0f}, 90th pct {np.percentile(ctl[:, 1], 90) * 100:+.0f}"
                  f" cm; ring centre ranks {int((ctl[:, 0] < h).sum())} of {len(ctl)} controls")  # fmt: skip


if __name__ == "__main__":
    main()
