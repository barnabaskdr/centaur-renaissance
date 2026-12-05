"""Draw the note's figures into out/fig/: the design schematic (fig1_design) and, from the result files, each frozen
test's pooled change and the eight IMERG sea events against their placebo bands (fig2_bands). The post_* PNGs redraw
those panels singly, the coastal control per farm and the IMERG test's power, for the Substack post.
Run from the research root: uv run src/lab.py run offshore-wind-coastal-rain src/offshore_wind_rain/figures.py"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from probe_common import figstyle

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
FAINT = figstyle.FAINT
POOLED = re.compile(
    r"pooled (?:farm-minus-control )?change ([-+][\d.]+)%; (?:permutation|placebo) 95% band "
    r"([-+][\d.]+) to ([-+][\d.]+)%"
)
TESTS = (
    ("Coast, E-OBS gauges", "out/event.txt"),
    ("Coast minus farm-free coast (post hoc)", "out/control.txt"),
    ("Sea, RADOLAN radar", "out/radar.log"),
    ("Coast, KNMI radar", "out/coast.txt"),
    ("Sea, EURADCLIM radar", "out/sea.txt"),
    ("Sea, IMERG satellite", "out/imerg.txt"),
)
SHORT = {
    "Inner Dowsing": "Inner Dowsing and Lynn",
    "Robin Rigg East": "Robin Rigg",
    "Rodsand II": "Rødsand II",
    "Amrumbank West": "Helgoland farms",
}
CONTROL = re.compile(r"^(.+?) \((\d{4})\): farm coast ([-+][\d.]+)%, control coast ([-+][\d.]+)%", re.M)
INJECT = re.compile(r"^inject ([-+]\d+)% of downwind rain: detected in ([\d.]+)", re.M)
FARM = {
    "Hornsea Project 2 (HOW02) Wind Farm": "Hornsea 2",
    "Seagreen Phase 1 Windfarm": "Seagreen",
    "Hollandse Kust (Noord)": "Hollandse Kust Noord",
}
EVENT = re.compile(r"^(.+?) \((\d{4})\): .*?change ([-+][\d.]+)%; .*?2\.5-97\.5% ([-+][\d.]+) to ([-+][\d.]+)%", re.M)


def _row(ax, *, y: float, v: float, lo: float, hi: float, colour: str) -> None:
    ax.barh(y, hi - lo, left=lo, height=0.55, color="#d9e6f5", lw=0)
    ax.plot([v, v], [y - 0.3, y + 0.3], color=colour, lw=2.2, solid_capstyle="butt")
    label = f"{v:+.1f}%".replace("-", "−")
    ax.annotate(
        label, (v, y + 0.3), xytext=(0, 1), textcoords="offset points", ha="center", va="bottom", fontsize=6, color=INK
    )


def _farm(ax, *, x0: float, y0: float, colour: str, ls: str = "-") -> None:
    ax.add_patch(Rectangle((x0, y0), 1.2, 1.0, fill=False, ec=colour, lw=1.0, ls=ls))
    if ls == "-":
        gx, gy = np.meshgrid(np.linspace(x0 + 0.2, x0 + 1.0, 4), np.linspace(y0 + 0.2, y0 + 0.8, 3))
        ax.plot(gx.ravel(), gy.ravel(), "1", color=INK, ms=5, mew=0.9)


def design() -> None:
    """Draw the design schematic, fig1_design."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    for ax in axs:
        ax.set(xlim=(0, 10), ylim=(0, 5), xticks=[], yticks=[], aspect="equal")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.add_patch(Rectangle((0, 0), 10, 5, color="#eef4fb", lw=0))
    ax = axs[0]
    ax.add_patch(
        Polygon([(7.6, 0), (10, 0), (10, 5), (8.4, 5), (8.0, 3.6), (8.3, 2.2), (7.7, 1.0)], color="#e9e4d8", lw=0)
    )
    ax.text(9.1, 4.5, "land", fontsize=7, color=INK2, ha="center")
    ax.add_patch(Rectangle((1.2, 1.5), 2.0, 2.0, color=INK2, alpha=0.18, lw=0))
    ax.add_patch(Rectangle((4.8, 1.5), 2.6, 2.0, color=BLUE, alpha=0.25, lw=0))
    _farm(ax, x0=3.4, y0=2.0, colour=INK)
    ax.add_patch(FancyArrowPatch((0.4, 4.4), (2.6, 4.4), arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.0))
    ax.text(0.4, 4.6, "daily wind", fontsize=6.5, color=INK)
    ax.text(2.2, 1.2, "upwind", fontsize=6.5, color=INK2, ha="center")
    ax.text(6.1, 1.2, "downwind", fontsize=6.5, color=BLUE, ha="center")
    ax.text(4.0, 3.2, "farm", fontsize=6.5, color=INK, ha="center")
    ax.text(5.0, 0.35, "(downwind − upwind) after opening minus before", fontsize=6.5, color=INK, ha="center")
    ax.set_title("a  Change at a farm", loc="left", fontsize=8, color=INK)
    ax = axs[1]
    for x0, y0 in ((0.6, 3.4), (2.4, 2.6), (0.9, 1.0), (6.6, 3.5), (8.3, 2.4), (7.0, 1.0), (2.8, 0.9), (8.2, 3.7)):
        _farm(ax, x0=x0, y0=y0, colour=INK2, ls="--")
    _farm(ax, x0=4.4, y0=2.0, colour=INK)
    ax.text(
        5.0, 0.35, "same footprint at farm-free places, or false opening years", fontsize=6.5, color=INK, ha="center"
    )
    ax.set_title("b  Placebo distribution", loc="left", fontsize=8, color=INK)
    _save(fig, name="fig1_design")


def _save(fig, *, name: str, pdf: bool = True) -> None:
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf") if pdf else ("png",):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)


def _tests(ax) -> None:
    for y, (_label, path) in enumerate(TESTS[::-1]):
        v, lo, hi = (float(x) for x in POOLED.findall(open(path).read())[0])
        _row(ax, y=y, v=v, lo=lo, hi=hi, colour=BLUE)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(TESTS)), labels=[t[0] for t in TESTS[::-1]], fontsize=7)
    ax.set(xlim=(-55, 50), xlabel="Pooled change in downwind or onshore rain (%)")


def _events(ax) -> None:
    text = open("out/imerg.txt").read()
    events = EVENT.findall(text)
    for y, (_name, _year, v, lo, hi) in enumerate(events[::-1]):
        _row(ax, y=y, v=float(v), lo=float(lo), hi=float(hi), colour=BLUE)
    pv, plo, phi = (float(x) for x in POOLED.findall(text)[0])
    _row(ax, y=len(events), v=pv, lo=plo, hi=phi, colour=ORANGE)
    ax.axvline(0, color=INK2, lw=0.8)
    short = [f"{SHORT.get(n.split('+')[0], n)} ({yr})" for n, yr, *_ in events[::-1]] + ["Pooled, eight events"]
    ax.set_yticks(range(len(events) + 1), labels=short, fontsize=7)
    ax.set(xlim=(-11, 11), xlabel="Change in downwind rain (%)")


def bands() -> None:
    """Draw each frozen test's pooled change against its placebo band."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    _tests(axs[0])
    axs[0].set_title("a  Five frozen tests and one post hoc control", loc="left", fontsize=8, color=INK)
    _events(axs[1])
    axs[1].set_title("b  IMERG openings at sea", loc="left", fontsize=8, color=INK)
    _save(fig, name="fig2_bands")


def post_single() -> None:
    """Redraw the two panels of fig2_bands as single figures for the post."""
    for name, draw in (("post_sea_events", _events), ("post_tests", _tests)):
        fig, ax = plt.subplots(figsize=(5.6, 3.0), constrained_layout=True)
        draw(ax)
        _save(fig, name=name, pdf=False)


def _cloud(ax, *, x: float, y: float, streaks: int) -> None:
    for dx, dy, r in ((-0.45, 0, 0.32), (0, 0.15, 0.42), (0.45, 0, 0.32), (0.2, -0.1, 0.3), (-0.2, -0.1, 0.3)):
        ax.add_patch(Circle((x + dx, y + dy), r, color="#d4d8de", lw=0))
    for i in range(streaks):
        sx = x - 0.5 + i * (1.0 / max(streaks - 1, 1))
        ax.plot([sx, sx - 0.12], [y - 0.45, y - 1.05], color=BLUE, lw=1.0)


def _turbine(ax, *, x: float, base: float) -> None:
    hub = base + 1.3
    ax.plot([x, x], [base, hub], color=INK, lw=1.1)
    for a in (90, 210, 330):
        ax.plot([x, x + 0.38 * np.cos(np.radians(a))], [hub, hub + 0.38 * np.sin(np.radians(a))], color=INK, lw=0.9)


def worry() -> None:
    """Sketch the question for the post: turbines slow the wind, and a model shifts rain from coast to farms."""
    fig, ax = plt.subplots(figsize=(7.0, 3.2), constrained_layout=True)
    ax.set(xlim=(0, 10), ylim=(0, 5), xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.add_patch(Rectangle((0, 0), 7.4, 0.6, color="#cfe0f3", lw=0))
    ax.add_patch(Polygon([(7.4, 0), (10, 0), (10, 0.95), (7.6, 0.8), (7.4, 0.6)], color="#e9e4d8", lw=0))
    ax.text(3.0, 0.22, "sea", fontsize=7, color=INK2, ha="center")
    ax.text(8.8, 0.3, "coast", fontsize=7, color=INK2, ha="center")
    for x in (2.0, 3.0, 4.0):
        _turbine(ax, x=x, base=0.6)
    for y in (1.3, 1.75):
        ax.add_patch(FancyArrowPatch((0.15, y), (1.6, y), arrowstyle="-|>", mutation_scale=9, color=INK, lw=1.2))
        ax.add_patch(FancyArrowPatch((4.75, y), (5.35, y), arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.9))
        ax.add_patch(FancyArrowPatch((5.85, y), (6.45, y), arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.9))
    ax.text(0.15, 2.0, "wind off the sea", fontsize=7, color=INK)
    ax.text(5.6, 2.0, "slower wind behind\nthe turbines (the wake)", fontsize=7, color=INK2, ha="center")
    _cloud(ax, x=3.0, y=3.95, streaks=6)
    _cloud(ax, x=8.7, y=3.95, streaks=2)
    ax.text(3.0, 4.65, "in the model: more rain over the farms", fontsize=7, color=BLUE, ha="center")
    ax.text(8.7, 4.65, "in the model: less rain on the coast", fontsize=7, color=ORANGE, ha="center")
    ax.text(
        5.85,
        3.3,
        "My question: did measured rain\nchange after real farms opened?",
        fontsize=7,
        color=INK,
        ha="center",
        weight="bold",
    )
    ax.set_title(
        "The worry: wind farms slow the wind, and in a climate model the coast gets less rain",
        loc="left",
        fontsize=8,
        color=INK,
    )
    _save(fig, name="post_worry", pdf=False)


def coast_control() -> None:
    """Draw each farm's coastal change beside the farm-free coast's over the same years."""
    rows = CONTROL.findall(open("out/control.txt").read())
    fig, ax = plt.subplots(figsize=(5.6, 2.6), constrained_layout=True)
    for y, (_name, _year, farm, control) in enumerate(rows[::-1]):
        ax.plot([float(farm), float(control)], [y, y], color=FAINT, lw=1.5, zorder=1)
        ax.scatter(float(farm), y, color=BLUE, s=28, zorder=2)
        ax.scatter(float(control), y, color=INK2, marker="D", s=22, zorder=2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(rows)), labels=[f"{FARM.get(n, n)} ({yr})" for n, yr, *_ in rows[::-1]], fontsize=7)
    ax.set_xlabel("Change in rain on onshore-wind days, after opening (%)")
    top = len(rows) - 1
    figstyle.label_at(ax, x=float(rows[0][2]), y=top + 0.45, text="coast near the farm", colour=BLUE, ha="center")
    figstyle.label_at(ax, x=float(rows[0][3]), y=top + 0.45, text="coast with no farm", colour=INK2, ha="center")
    ax.set_ylim(-0.6, top + 0.8)
    _save(fig, name="post_coast_control", pdf=False)


def power() -> None:
    """Draw the share of placebo draws in which an injected change is detected, by its size."""
    hits = [(int(v), float(f)) for v, f in INJECT.findall(open("out/referee_power.log").read())]
    fig, ax = plt.subplots(figsize=(5.0, 2.8), constrained_layout=True)
    for sign, colour, label in ((-1, ORANGE, "drier"), (1, BLUE, "wetter")):
        pts = sorted((abs(v), 100 * f) for v, f in hits if v * sign > 0)
        ax.plot(*zip(*pts, strict=True), marker="o", color=colour, ms=4, lw=1.4)
        figstyle.label_at(ax, x=pts[0][0], y=pts[0][1], text=label, colour=colour, ha="right")
    ax.axhline(95, color=INK2, lw=0.8, ls=":")
    ax.set(
        xlim=(0, 16),
        ylim=(0, 105),
        xlabel="Change added to downwind rain (%)",
        ylabel="Placebo draws where it is detected (%)",
    )
    _save(fig, name="post_power", pdf=False)


if __name__ == "__main__":
    figstyle.apply()
    design()
    bands()
    post_single()
    worry()
    coast_control()
    power()
