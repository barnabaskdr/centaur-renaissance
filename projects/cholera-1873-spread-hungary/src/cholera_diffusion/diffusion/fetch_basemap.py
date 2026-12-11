"""Fetch the maps' Natural Earth base (public domain, the release the world atlas pins): 1:10m land borders, rivers
and lakes, and the 1:10m greyscale shaded relief cropped to the map frame, into dl/basemap/.
Usage: lab.py run cholera-1873-spread-hungary cholera_diffusion.diffusion.fetch_basemap
"""

import io
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

from cholera_diffusion.basemap import EXTENT, RELIEF

OUT = Path("dl/basemap")
NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
VECTORS = ("ne_10m_admin_0_boundary_lines_land", "ne_10m_rivers_lake_centerlines", "ne_10m_lakes")
SHADE = "https://naciscdn.org/naturalearth/10m/raster/SR_HR.zip"
SHADE_PX_PER_DEG = 60  # SR_HR is 21600 × 10800 over the whole globe, plate carrée


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "research-probe/0.1"})
    with urllib.request.urlopen(req, timeout=300) as fh:
        return fh.read()


def main() -> int:
    """Fetch the vectors whole and crop the relief to the map frame."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name in VECTORS:
        data = _get(f"{NE}{name}.geojson")
        (OUT / f"{name}.geojson").write_bytes(data)
        print(f"{name}: {len(data) // 1024} KB")
    with zipfile.ZipFile(io.BytesIO(_get(SHADE))) as zf:
        tif = next(n for n in zf.namelist() if n.lower().endswith(".tif"))
        Image.MAX_IMAGE_PIXELS = None  # a trusted 233-megapixel publisher raster
        shade = Image.open(io.BytesIO(zf.read(tif)))
    west, east, south, north = EXTENT
    px = [round(v * SHADE_PX_PER_DEG) for v in (west + 180, 90 - north, east + 180, 90 - south)]
    box = (px[0], px[1], px[2], px[3])
    shade.crop(box).save(OUT / RELIEF)
    print(f"relief: {tif} cropped to {box}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
