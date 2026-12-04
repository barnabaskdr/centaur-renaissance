"""Draw the note's figure into out/fig/: the u000 field's bare-earth hillshade with its rings, where the 298 rings lie,
and the median plane-detrended bare-ground profile to 4 radii across rings and control circles (cold_read_checks.py
profile).
Run from the probe folder: uv run python -m boreal_rings.figures.note_figure"""

import csv
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm
from probe_common import figstyle
from probe_common.figstyle import BLUE, INK, INK2, ORANGE, label_at

OUT = "out/fig"
HILLSHADE = "results/u000_ombre.png"  # lidar_wms_chips.py lidar_ombre, MRNF lidar, CC BY 4.0
VIEW = (49.70189, -79.21457, 1.25)  # u000's centre and half-side in km, as lidar_wms_chips.py fetched it
THEN = "results/airphoto-review"  # aligned 1936-38 stacks, NAPL previews
NOW = "results/then-now"  # lidar_wms_chips.py chips of the same window, MRNF lidar, CC BY 4.0
TILE = "stackA_11"
TILE_M = 2600.0  # side of a stack tile on the ground
CROP = (0.0, 0.42, 0.55, 0.97)  # x0, y0, x1, y1 of the tile shown, as fractions: the ring-dense south-west
PROFILE = "results/referee_profile.npz"  # cold_read_checks.py profile
# MRNF lidar_mhc legend: each class's RGB and its upper bound in metres (GetLegendGraphic, read 2026-12-03).
MHC_CLASSES = (
    ((255, 255, 255), 0.5), ((225, 225, 225), 2), ((160, 160, 160), 4), ((60, 60, 60), 7), ((255, 215, 127), 10),
    ((214, 122, 0), 12), ((255, 190, 232), 14), ((229, 61, 242), 17), ((152, 230, 0), 19), ((38, 115, 0), 21),
    ((115, 178, 255), 23), ((0, 77, 168), 26), ((230, 0, 0), 30), ((115, 0, 0), 33),
)  # fmt: skip
HALO = [patheffects.withStroke(linewidth=2.6, foreground="white")]


def _scale(ax: plt.Axes, *, x1: float, y1: float, side: float, metres: float, km: float) -> None:
    bar = metres / 1000 / km * side
    ax.plot([x1 - 0.06 * side - bar, x1 - 0.06 * side], [y1 - 0.04 * side] * 2, color=INK, lw=1.5, path_effects=HALO)
    ax.text(x1 - 0.06 * side - bar / 2, y1 - 0.06 * side, f"{metres:.0f} m", ha="center", fontsize=8, color=INK,
            path_effects=HALO)  # fmt: skip


def _north(ax: plt.Axes, *, x0: float, y0: float, side: float) -> None:
    ax.annotate("N", xy=(x0 + 0.05 * side, y0 + 0.03 * side), xytext=(x0 + 0.05 * side, y0 + 0.11 * side),
                ha="center", fontsize=8, color=INK, path_effects=HALO,
                arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.2})  # fmt: skip


def _canopy(img: np.ndarray) -> np.ndarray:
    rgb = (img[..., :3] * 255).round().astype(int)
    height = np.full(rgb.shape[:2], np.nan)
    for colour, top in MHC_CLASSES:
        height[(rgb == colour).all(axis=-1)] = top
    return height


def rings() -> None:
    """Draw the rings figure: field A's rings, the ring map and the bare-ground profile."""
    rows = list(csv.DictReader(open("data/trough.csv")))
    prof = np.load(PROFILE)
    x = (np.arange(len(prof["ring_med"])) + 0.5) / 10
    ring = [r for r in rows if r["kind"] == "ring"]
    # Drawn at the 150 mm text width it prints at, so labels stay 8 pt; the profile takes the full height on the right.
    fig = plt.figure(figsize=(5.9, 4.3), constrained_layout=True)
    mosaic = fig.subplot_mosaic("AC;BC", width_ratios=(1, 1.35), height_ratios=(1.6, 1))
    axs = [mosaic[k] for k in "ABC"]
    ax = axs[0]
    shade = plt.imread(HILLSHADE)
    side = shade.shape[1]
    ax.imshow(shade[..., :3])
    lat0, lon0, km = VIEW
    px = side / 2 / km
    shown = 0
    for r in json.load(open("data/rings-298.json")):
        cx = side / 2 + (r["lon"] - lon0) * 111.2 * np.cos(np.radians(lat0)) * px
        cy = side / 2 - (r["lat"] - lat0) * 111.2 * px
        rad = r["d"] / 2000 * px
        if -rad < cx < side + rad and -rad < cy < side + rad:
            ax.add_patch(plt.Circle((cx, cy), rad, fill=False, ec=BLUE, lw=1.1, path_effects=HALO))
            shown += 1
    print(f"field A view: {shown} rings drawn")
    ax.set(xlim=(0, side), ylim=(side, 0))
    _scale(ax, x1=side, y1=side, side=side, metres=500, km=2 * km)
    _north(ax, x0=0, y0=0, side=side)
    ax.set_axis_off()
    ax.set_title("a  Field A: rings on bare ground", loc="left", color=INK)
    ax = axs[1]
    lat = np.array([float(r["lat"]) for r in ring])
    ax.plot([float(r["lon"]) for r in ring], lat, "o", color=BLUE, ms=1.4, alpha=0.6, mec="none")
    ax.set_aspect(1 / np.cos(np.radians(lat.mean())))
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"b  {len(ring)} rings with a terrain model", loc="left", color=INK)
    ax = axs[2]
    for kind, colour, ls, _name in (("ring", BLUE, "-", "Rings"), ("control", ORANGE, "--", "Control circles")):
        ax.fill_between(x, 100 * prof[f"{kind}_lo"], 100 * prof[f"{kind}_hi"], color=colour, alpha=0.2, lw=0)
        ax.plot(x, 100 * prof[f"{kind}_med"], color=colour, ls=ls, lw=1.5)
    label_at(ax, 1.45, 100 * prof["ring_med"][14] + 14, f"Rings ({int(prof['ring_n']):,})", BLUE)
    label_at(ax, 1.9, 100 * prof["control_med"][19] - 14, f"Control circles ({int(prof['control_n']):,})", ORANGE)
    ax.axvspan(0.7, 1.3, color=INK2, alpha=0.08, lw=0)
    ax.text(1.0, 0.98, "ring edge", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlabel("Distance from center (ring radii)")
    ax.set_ylabel("Height above plane fit at 2–4 radii (cm)")
    ax.set_title("c  Median bare-ground profile", loc="left", color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_rings.{ext}")
    plt.close(fig)


def then_now() -> None:
    """Draw one tile's air photo beside its lidar canopy and bare ground."""
    page = open(f"{THEN}/review.html").read()
    found = re.search(rf'"key": "{TILE}".*?"rings": (\[\[.*?\]\])', page)
    if found is None:
        raise SystemExit(f"{TILE} is not on the air-photo review page")
    known = json.loads(found[1])
    marks = [r for r in csv.DictReader(open("data/airphoto/marks-2026-11-25b.csv")) if r["frame"] == TILE and r["x"]]
    small = [r for r in csv.DictReader(open("data/airphoto/marks-small-2026-11-29.csv")) if r["tile"] == TILE]
    # A 2 x 2 grid at the 150 mm text width; the fourth cell holds the canopy scale and the marker key.
    fig = plt.figure(figsize=(5.9, 6.1), constrained_layout=True)
    mosaic = fig.subplot_mosaic("AB;CD")
    axs = [mosaic[k] for k in "ABC"]
    panels = (
        (f"{THEN}/img/{TILE}o.jpg", "a  Air photos, 1936–38"),
        (f"{NOW}/{TILE}_mhc.png", "b  Lidar canopy height"),
        (f"{NOW}/{TILE}_ombre.png", "c  Lidar bare ground"),
    )
    for ax, (path, title) in zip(axs, panels, strict=False):
        img = plt.imread(path)
        side = img.shape[1]
        if path.endswith("_mhc.png"):
            bounds = [0.0] + [top for _, top in MHC_CLASSES]
            shown = ax.imshow(
                _canopy(img), cmap="Greens", norm=BoundaryNorm(bounds, ncolors=256), interpolation="nearest"
            )
            bar = fig.colorbar(shown, cax=mosaic["D"].inset_axes((0.06, 0.8, 0.88, 0.07)), orientation="horizontal",
                               ticks=[0, 4, 10, 17, 26])  # fmt: skip
            bar.set_label("Canopy height in panel b (m)", fontsize=8)
            bar.ax.tick_params(labelsize=8)
        else:
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        for x, y, r in known:
            ax.add_patch(plt.Circle((x * side, y * side), r * side, fill=False, ec=ORANGE, lw=1.3, path_effects=HALO))
        for m in small:
            xy = (float(m["x"]) * side, float(m["y"]) * side)
            ax.add_patch(plt.Circle(xy, float(m["r"]) * side, fill=False, ec=BLUE, lw=1.1, ls=(0, (3, 1.5)),
                                    path_effects=HALO))  # fmt: skip
        if path.endswith("o.jpg"):
            for m in marks:
                ax.plot(float(m["x"]) * side, float(m["y"]) * side, "+", color=BLUE, ms=10, mew=2.0, path_effects=HALO)
        x0, y0, x1, y1 = (f * side for f in CROP)
        ax.set(xlim=(x0, x1), ylim=(y1, y0))
        ax.set_axis_off()
        _scale(ax, x1=x1, y1=y1, side=side, metres=250, km=TILE_M / 1000)
        _north(ax, x0=x0, y0=y0, side=side)
        ax.set_title(title, loc="left", color=INK)
    key = mosaic["D"]
    key.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    key.set_axis_off()
    key.add_patch(plt.Circle((0.1, 0.48), 0.045, fill=False, ec=ORANGE, lw=1.3))
    key.add_patch(plt.Circle((0.1, 0.34), 0.045, fill=False, ec=BLUE, lw=1.1, ls=(0, (3, 1.5))))
    key.plot(0.1, 0.2, "+", color=BLUE, ms=10, mew=2.0)
    for y, text in (
        (0.48, "Mapped ring"),
        (0.34, "Ring marked later on\nthe canopy view"),
        (0.2, "My mark on the\nair photos"),
    ):
        key.text(0.2, y, text, va="center", fontsize=8, color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig2_then_now.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    rings()
    then_now()
