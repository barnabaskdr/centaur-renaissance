"""Stitch Esri World Imagery zoom-16 tiles into each view's 2.5 km square at 1000 px (the lidar frame), plus the sharp
Wayback archive capture least like it (another date or season), for lidar_confirm_page.py's satellite mode.
Usage: esri_imagery_views.py VIEWS_JSON [now] (writes data/sat/{view}.png; unless `now`, data/sat-alt/ too)"""

import io
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
Z, HALF_M, N = 16, 1250.0, 1000
TILE = 256
WAYBACK = "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{n}/{z}/{y}/{x}"
# Releases whose tiles differed at a ring view (2026-11-23 scan of all 199); 2014-02-20 is coarse Landsat-like imagery.
VIEWS_AT_ONCE = 4  # one at a time took about 70 s a view
RELEASES = {"2014-07-02": 3026, "2020-04-29": 15045, "2021-03-17": 5359, "2022-05-18": 5314, "2023-04-05": 37890}


def _world_px(lat: float, *, lon: float, z: int = Z) -> tuple[float, float]:
    n = TILE * 2**z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def _tile(url: str, xy: tuple[int, int], z: int = Z) -> Image.Image:
    req = urllib.request.Request(url.format(z=z, y=xy[1], x=xy[0]), headers={"User-Agent": "ring-check/1"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return Image.open(io.BytesIO(r.read())).convert("RGB")
        except urllib.error.HTTPError:
            raise  # a 404 means the release has no tile here; alternate() handles it
        except OSError:  # dropped connections and timeouts: the tile server sheds load under parallel views
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def view(url: str, lat: float, lon: float, z: int = Z, n: int = N) -> Image.Image:
    """Return the view's 2.5 km square at n px from tile template URL's zoom-z tiles."""
    dlat, dlon = HALF_M / 111320, HALF_M / (111320 * math.cos(math.radians(lat)))
    x0, y0 = _world_px(lat + dlat, lon=lon - dlon, z=z)
    x1, y1 = _world_px(lat - dlat, lon=lon + dlon, z=z)
    tiles = [
        (tx, ty)
        for ty in range(int(y0 // TILE), int(y1 // TILE) + 1)
        for tx in range(int(x0 // TILE), int(x1 // TILE) + 1)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        imgs = dict(zip(tiles, pool.map(lambda t: _tile(url=url, xy=t, z=z), tiles), strict=False))
    ox, oy = tiles[0][0] * TILE, tiles[0][1] * TILE
    canvas = Image.new("RGB", ((tiles[-1][0] + 1) * TILE - ox, (tiles[-1][1] + 1) * TILE - oy))
    for (tx, ty), im in imgs.items():
        canvas.paste(im, (tx * TILE - ox, ty * TILE - oy))
    return canvas.crop((round(x0 - ox), round(y0 - oy), round(x1 - ox), round(y1 - oy))).resize(
        (n, n), Image.Resampling.LANCZOS
    )


def _grey(img: Image.Image) -> np.ndarray:
    g = np.asarray(ImageOps.grayscale(img), dtype=float)
    return (g - g.mean()) / max(g.std(), 1)


def _sharpness(img: Image.Image) -> float:
    return float(np.asarray(ImageOps.grayscale(img).filter(ImageFilter.FIND_EDGES), dtype=float).var())


def alternate(now: Image.Image, *, lat: float, lon: float) -> tuple[str, Image.Image]:
    """Return the archive capture at least half as sharp as NOW that differs most from it, with its release date."""
    floor, best = _sharpness(now) / 2, ("", now, -1.0)
    for date, n in RELEASES.items():
        try:
            img = view(url=WAYBACK.replace("{n}", str(n)), lat=lat, lon=lon)
        except urllib.error.HTTPError as err:
            if err.code != 404:  # a release without imagery here has no tile
                raise
            continue
        diff = float(np.abs(_grey(img) - _grey(now)).mean())
        if _sharpness(img) >= floor and diff > best[2]:
            best = (date, img, diff)
    return best[0], best[1]


def main(views: str, alt: bool) -> None:
    """Write today's image, and with alt the archive one, for every view in VIEWS_JSON that does not have them yet."""
    for d in ("data/sat", "data/sat-alt"):
        Path(d).mkdir(parents=True, exist_ok=True)
    dates_path = Path("data/sat-alt/alt.json")
    dates = json.loads(dates_path.read_text()) if dates_path.exists() else {}
    lock = threading.Lock()

    def one(v: dict) -> None:
        sat = Path(f"data/sat/{v['view']}.png")
        now = Image.open(sat).convert("RGB") if sat.exists() else view(url=URL, lat=v["lat"], lon=v["lon"])
        now.save(sat)
        if not alt:
            print(v["view"], flush=True)
            return
        date, old = alternate(now=now, lat=v["lat"], lon=v["lon"])
        old.save(f"data/sat-alt/{v['view']}.png")
        with lock:
            dates[v["view"]] = date
            dates_path.write_text(json.dumps(dates, indent=1))
        print(v["view"], date or "none differs", flush=True)

    with ThreadPoolExecutor(max_workers=VIEWS_AT_ONCE) as pool:  # each view already fetches its tiles in parallel
        todo = [
            v
            for v in json.load(open(views))
            if v["view"] not in dates and (alt or not Path(f"data/sat/{v['view']}.png").exists())
        ]
        list(pool.map(one, todo))


if __name__ == "__main__":
    main(views=sys.argv[1], alt="now" not in sys.argv[2:])
