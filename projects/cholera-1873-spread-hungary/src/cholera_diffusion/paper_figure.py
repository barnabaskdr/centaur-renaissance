"""Draw the paper's figures: onset day against straight-line distance from Munkács, for the 99 dated towns
(out/diffusion_1873.tsv) and the dated county rows (out/county_gazette.log), each with its least-squares line,
and a map of the towns shaded by onset day over the 1872 railways and rivers;
writes out/paper-figure/figure1 and figure2 as .png and .tif."""

import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from probe_common import figstyle
from probe_common.figstyle import BLUE, INK2, ORANGE

from cholera_diffusion import basemap

OUT = Path("out/paper-figure")
COUNTY_ROW = re.compile(r"^\s{4}(.+?)\s+day\s+([+-]?\d+)\s+km\s+([\d.]+)\s+rail [01]$")


def _rows() -> list[dict[str, str]]:
    with Path("out/diffusion_1873.tsv").open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _towns() -> tuple[np.ndarray, np.ndarray]:
    rows = _rows()
    return np.array([float(r["gc_km_seed"]) for r in rows]), np.array([float(r["day"]) for r in rows])


def _counties() -> tuple[np.ndarray, np.ndarray]:
    found = [COUNTY_ROW.match(line) for line in Path("out/county_gazette.log").read_text().splitlines()]
    rows = [(float(m[3]), float(m[2])) for m in found if m]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def _save(*, fig: Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # The venue takes 300 dpi or more at print size, in TIFF among its native formats.
    for suffix in (".png", ".tif"):
        fig.savefig(OUT / f"{stem}{suffix}", bbox_inches="tight", dpi=600)
        print(f"wrote {OUT / stem}{suffix}")


def _map() -> None:
    rows = _rows()
    lon, lat = np.array([float(r["lon"]) for r in rows]), np.array([float(r["lat"]) for r in rows])
    day = np.array([float(r["day"]) for r in rows])
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ways = basemap.draw(ax, scale=0.6)
    # cividis: an ordered scale that reads the same in every common colour-vision deficiency.
    dots = ax.scatter(lon, lat, c=day, cmap="cividis", s=16, edgecolors="black", linewidths=0.5, zorder=2)
    for r in rows:
        if r["place"] in ("Munkács", "Pest"):
            figstyle.label_at(ax, x=float(r["lon"]), y=float(r["lat"]), text=r["place"], colour="black")
    # The venue requires a map's scale and orientation: a 100 km bar at the frame's mid latitude, north up.
    west, east, south, north = basemap.EXTENT
    mid = (south + north) / 2
    x0, y0 = west + 0.3, south + 0.3
    ax.plot([x0, x0 + 100 / (111.32 * np.cos(np.radians(mid)))], [y0, y0], color="black", lw=1.5, zorder=3)
    ax.text(x0, y0 + 0.1, "100 km", fontsize=7, zorder=3)
    ax.annotate(
        "N",
        xy=(east - 0.4, north - 0.2),
        xytext=(east - 0.4, north - 0.9),
        fontsize=7,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.8},
        zorder=3,
    )
    ax.set_xlabel("Longitude (°E)", fontsize=7)
    ax.set_ylabel("Latitude (°N)", fontsize=7)
    ax.tick_params(labelsize=7, labelcolor="black")
    bar = fig.colorbar(dots, ax=ax, shrink=0.8)
    bar.set_label("Onset, days from 1 December 1872", fontsize=7)
    bar.ax.tick_params(labelsize=7, labelcolor="black")
    print(f"map: n {len(rows)}, day {day.min():+.0f} to {day.max():+.0f}, rail ways open by 1872 {ways}")
    _save(fig=fig, stem="figure2")


def main() -> None:
    """Draw and save the figures."""
    figstyle.apply()
    fig, ax = plt.subplots(figsize=(3.35, 2.8))
    for (km, day), colour, name, filled in (
        (_towns(), BLUE, "towns", True),
        (_counties(), ORANGE, "county seats", False),
    ):
        slope, intercept = np.polyfit(km, day, deg=1)
        print(f"{name}: n {len(km)}, day = {intercept:+.1f} {slope:+.3f} × km")
        ax.plot(km, day, "o", ms=3, color=colour, mfc=colour if filled else "none", mew=0.8, alpha=0.85)
        xs = np.array([0, km.max()])
        ax.plot(xs, intercept + slope * xs, color=colour, lw=1.2)
        figstyle.label_at(ax, x=xs[1], y=intercept + slope * xs[1], text=f"{name} ({len(km)})", colour=colour)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlabel("Straight-line distance from Munkács (km)", fontsize=7)
    ax.set_ylabel("Onset, days from 1 December 1872", fontsize=7)
    ax.tick_params(labelsize=7, labelcolor="black")
    _save(fig=fig, stem="figure1")
    _map()


if __name__ == "__main__":
    main()
