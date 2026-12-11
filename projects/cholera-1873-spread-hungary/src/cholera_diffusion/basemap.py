"""Draw the maps' ground: Natural Earth shaded relief tinted with the world atlas's land cream, present-day land
borders, lakes and rivers, and the OpenHistoricalMap railways open in 1872, in plate carrée lon/lat.
fetch_basemap.py and fetch_network.py fill dl/; the paper's and the post's maps both draw on this ground."""

import json
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from PIL import Image

from cholera_diffusion.diffusion.build_diffusion import open_rail

EXTENT = (16.0, 26.6, 44.4, 49.7)  # west, east, south, north: the Kingdom of Hungary with a margin
RELIEF = "relief_sr_hr.png"
BASE = Path("dl/basemap")
LAND = "#e6dfd0"  # the world atlas's day land colour (site/src/colour.ts LAND_CREAM)
WATER = "#7ea6c4"
BORDER = "#8c8478"
RAIL = "#2b2b2b"


def _lines(name: str) -> list[np.ndarray]:
    out = []
    for feature in json.loads((BASE / f"{name}.geojson").read_text())["features"]:
        geom = feature["geometry"]
        parts = [geom["coordinates"]] if geom["type"] in ("LineString", "Polygon") else geom["coordinates"]
        for part in parts:
            out.extend(np.asarray(ring) for ring in (part if geom["type"].endswith("Polygon") else [part]))
    west, east, south, north = EXTENT
    return [a for a in out if ((a[:, 0] > west) & (a[:, 0] < east) & (a[:, 1] > south) & (a[:, 1] < north)).any()]


def draw(ax: Axes, *, scale: float) -> int:
    """Draw the ground under the towns, line widths times scale, and return the count of 1872 railway ways."""
    west, east, south, north = EXTENT
    shade = np.asarray(Image.open(BASE / RELIEF).convert("L"), dtype=float)
    # Flat land reads as plain cream; slopes darken it by at most a third, so the dots stay the strongest ink.
    light = np.clip(shade / np.percentile(shade, 90), 0, 1)[..., None] * 0.35 + 0.65
    cream = np.array([int(LAND[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    ax.imshow(light * cream, extent=EXTENT, origin="upper", interpolation="bilinear", zorder=0)
    for ring in _lines("ne_10m_lakes"):
        ax.fill(ring[:, 0], ring[:, 1], color=WATER, alpha=0.6, lw=0, zorder=1)
    for line in _lines("ne_10m_rivers_lake_centerlines"):
        ax.plot(line[:, 0], line[:, 1], color=WATER, lw=0.7 * scale, solid_capstyle="round", zorder=1)
    for line in _lines("ne_10m_admin_0_boundary_lines_land"):
        ax.plot(line[:, 0], line[:, 1], color=BORDER, lw=0.5 * scale, ls=(0, (4, 2)), zorder=1)
    rail = open_rail(Path("dl/data/ohm_rail.json"))
    for way in rail:
        pts = np.array([(p["lon"], p["lat"]) for p in way.get("geometry", [])])
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color=RAIL, lw=0.6 * scale, zorder=1.5)
    ax.set(xlim=(west, east), ylim=(south, north))
    ax.set_aspect(1 / np.cos(np.radians((south + north) / 2)))
    return len(rail)
