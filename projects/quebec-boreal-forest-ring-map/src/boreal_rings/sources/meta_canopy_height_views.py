"""Fetch 2.5 km views of Meta/WRI's global 1 m canopy height map (Tolan et al. 2024; public S3 COGs keyed by zoom-9
quadkey, EPSG:3857, metres), blurred and stretched as lidar_canopy_views.py does, taller canopy brighter.
Usage: meta_canopy_height_views.py OUTDIR name,lat,lon ..."""

import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageFilter
from rasterio.warp import transform as reproject
from rasterio.windows import from_bounds

URL = "/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{}.tif"
ZOOM, HALF_M, PX, BLUR = 9, 1250.0, 1000, 4


def quadkey(lat: float, *, lon: float) -> str:
    """Return the zoom-9 Bing quadkey of the tile holding a point."""
    n = 2**ZOOM
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return "".join(str(((x >> i) & 1) + 2 * ((y >> i) & 1)) for i in range(ZOOM - 1, -1, -1))


def view(lat: float, lon: float) -> np.ndarray:
    """Return a PX-square canopy-height array (m) on a 2.5 km ground square centred on the point."""
    (mx,), (my,) = reproject("EPSG:4326", "EPSG:3857", [lon], [lat])
    half = HALF_M / math.cos(math.radians(lat))  # web-mercator metres per ground metre
    with rasterio.open(URL.format(quadkey(lat=lat, lon=lon))) as src:
        win = from_bounds(mx - half, my - half, mx + half, my + half, src.transform)
        return src.read(1, window=win, out_shape=(PX, PX), boundless=True, fill_value=0).astype(np.float32)


def main() -> None:
    """Write OUTDIR/<name>.png for each name,lat,lon argument."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[2:]:
        name, lat, lon = arg.split(",")
        h = view(lat=float(lat), lon=float(lon))
        g = Image.fromarray((np.clip(h / max(h.max(), 1), 0, 1) * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(BLUR)
        )
        a = np.asarray(g).astype(float)
        lo, hi = np.percentile(a, [2, 98])
        Image.fromarray((np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)).save(out / f"{name}.png")
        print(name, f"mean {h.mean():.1f} m", flush=True)


if __name__ == "__main__":
    main()
