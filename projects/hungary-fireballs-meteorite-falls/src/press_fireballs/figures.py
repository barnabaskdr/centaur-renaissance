"""Draw the paper's end-point figure into out/fig/: each coded station's ±22.5° vanishing sector for the three events
that meet the path rule and the 17 July 1914 near-miss, the overlap area, the check position and present-day borders.
Run with lab.py run and the plots group."""

import csv
import json
import math
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Wedge
from probe_common import figstyle

from press_fireballs.triangulate_paths import HALF, KM_PER_DEG, POINTS

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
EVENTS = ("1905-06-11", "1914-05-24", "1935-04-01", "1914-07-17")
LOGGED = re.compile(r"^(\S+): .*?stations (.+?); overlap \d+ km2 at ([\d.]+)N ([\d.]+)E; travel (\d+)°.*path (yes|no)")
REACH, HALF_SPAN = 400.0, 170.0
BORDERS = "dl/ne_50m_admin_0_countries.geojson"
# check positions: Kisvarsány as cold_read_checks.py geocoded it, Az Időjárás's Orosháza burst,
# Nyírábrány's catalogue position
CHECK = {"1914-05-24": ("Kisvarsány", 48.145, 22.298), "1935-04-01": ("Orosháza", 46.5583, 20.672),
         "1914-07-17": ("Nyírábrány", 47.55, 22.025)}  # fmt: skip


def _rings() -> list[np.ndarray]:
    out = []
    for f in json.load(open(BORDERS))["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        out += [np.array(p[0]) for p in polys if 13 < np.mean(np.array(p[0])[:, 0]) < 32]
    return out


def end_points() -> None:
    """Draw each event's station sectors, overlap, check position and borders."""
    logged = {m.group(1): m.groups()[1:] for ln in open("out/triangulate.log") if (m := LOGGED.match(ln))}
    where = {r["station"]: r for r in csv.DictReader(open("out/fireball_stations.tsv"), delimiter="\t") if r["lat"]}
    codes = list(csv.DictReader(open("out/fireball_triangulation_codes.tsv"), delimiter="\t"))
    rings = _rings()
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.6), constrained_layout=True)
    labels: list[tuple[plt.Axes, str, float, float]] = []
    for ax, event in zip(axs.flat, EVENTS, strict=True):
        names, lat0, lon0, track, path = logged[event]
        lat0, lon0 = float(lat0), float(lon0)
        used = set(names.split(", "))
        kx = KM_PER_DEG * math.cos(math.radians(lat0))
        for ring in rings:
            ax.plot((ring[:, 0] - lon0) * kx, (ring[:, 1] - lat0) * KM_PER_DEG, color=INK2, lw=0.5)
        gx, gy = np.meshgrid(np.arange(-HALF_SPAN, HALF_SPAN, 2.0), np.arange(-HALF_SPAN, HALF_SPAN, 2.0))
        inside = np.ones_like(gx, dtype=bool)
        for row in codes:
            if row["event"] != event or not row["vanish"] or row["station"] not in where:
                continue
            x = (float(where[row["station"]]["lon"]) - lon0) * kx
            y = (float(where[row["station"]]["lat"]) - lat0) * KM_PER_DEG
            # compass bearings run clockwise from north; matplotlib angles run anticlockwise from east
            mid = 90.0 - POINTS[row["vanish"]]
            colour = BLUE if row["station"] in used else INK2
            if row["station"] in used:
                az = np.degrees(np.arctan2(gx - x, gy - y)) % 360
                inside &= np.abs((az - POINTS[row["vanish"]] + 180) % 360 - 180) <= HALF
            if colour == BLUE:
                ax.add_patch(Wedge((x, y), REACH, mid - HALF, mid + HALF, color=BLUE, alpha=0.18, lw=0))
            else:
                ax.add_patch(Wedge((x, y), REACH, mid - HALF, mid + HALF, fill=False, ec=INK2, lw=0.6, ls="--"))
            ax.plot(x, y, "o", color=colour, ms=3.5)
            if (
                row["station"] != CHECK.get(event, ("",))[0]
            ):  # a station at the check position is named once, by the star
                labels.append((ax, row["station"], x, y))
        ax.contour(gx, gy, inside.astype(float), levels=[0.5], colors=ORANGE, linewidths=1.0)
        ax.plot(0, 0, "D", color=ORANGE, ms=5)
        if event in CHECK:
            name, clat, clon = CHECK[event]
            cx, cy = (clon - lon0) * kx, (clat - lat0) * KM_PER_DEG
            ax.plot(cx, cy, "*", color=INK, ms=8)
            labels.insert(0, (ax, f"{name} (check)", cx, cy))
        dx, dy = math.sin(math.radians(float(track))), math.cos(math.radians(float(track)))
        ax.annotate("", (40 * dx, 40 * dy), (-40 * dx, -40 * dy), arrowprops={"arrowstyle": "->", "color": INK})
        verdict = "meets the path rule" if path == "yes" else "near-miss, one travel direction"
        ax.set_title(f"{event}, {verdict}", loc="left", fontsize=8, color=INK)
        ax.set_xlim(-HALF_SPAN, HALF_SPAN)
        ax.set_ylim(-HALF_SPAN, HALF_SPAN)
        ax.set_aspect("equal")
        ax.set_xlabel(f"km east of {lon0:.2f}°E")
        ax.set_ylabel(f"km north of {lat0:.2f}°N")
    fig.canvas.draw()
    _place(fig=fig, labels=labels)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_endpoints.{ext}")
    plt.close(fig)


# offsets in points, tried in order; the first whose box clears every placed label and marker wins
OFFSETS = ((4, 3, "left"), (4, -10, "left"), (-4, 3, "right"), (-4, -10, "right"), (0, 7, "center"),
           (0, -15, "center"), (8, 12, "left"), (-8, 12, "right"), (8, -20, "left"), (-8, -20, "right"))  # fmt: skip


def _place(fig: plt.Figure, *, labels: list[tuple[plt.Axes, str, float, float]]) -> None:
    renderer = fig.canvas.get_renderer()  # ty: ignore[unresolved-attribute]  # Agg canvases have it
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    placed: dict[plt.Axes, list] = {}
    for ax, _, x, y in labels:
        px, py = ax.transData.transform((x, y))
        placed.setdefault(ax, []).append((px - 3, py - 3, px + 3, py + 3))
    for ax, name, x, y in labels:
        tried = []
        for dx, dy, ha in OFFSETS:
            t = ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK, ha=ha,
                            path_effects=halo)  # fmt: skip
            bb = t.get_window_extent(renderer=renderer)
            hits = sum(not (bb.x1 < a or bb.x0 > c or bb.y1 < b or bb.y0 > d) for a, b, c, d in placed[ax])
            tried.append((hits, len(tried), t, (bb.x0, bb.y0, bb.x1, bb.y1)))
            if hits == 0:
                break
        _, _, keep, box = min(tried, key=lambda r: r[:2])
        for _, _, t, _ in tried:
            if t is not keep:
                t.remove()
        placed[ax].append(box)


if __name__ == "__main__":
    figstyle.apply()
    end_points()
