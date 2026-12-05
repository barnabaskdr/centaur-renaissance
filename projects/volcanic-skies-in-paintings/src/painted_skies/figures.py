"""Draw the note's figure into out/fig/ from logged outputs: Zerefos et al. 2007's Table B1 log R/G by
year and the after-minus-before sky colour per eruption (intervals.csv); two of Friedrich's paintings with their R/G;
the post's explainer schematic, and its per-eruption shifts, counts and detection power from the referee_*.log files.
Arguments: none   (run with lab.py run volcanic-skies-in-paintings painted_skies.figures)"""

import csv
import math
import os
import re
import statistics

import matplotlib.pyplot as plt
import numpy as np
from probe_common import figstyle

from painted_skies.eruptions.pooled_eruptions import EVENTS

RES = "out"
OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
# Public-domain images via Wikimedia Commons, matched to Table B1 rows by title and year
STRATA = re.compile(
    r"^(Zerefos Table B1|Sunset skies|Their painters' landscapes): "
    r"(\d+) after, (\d+) before, after minus before ([-+.\d]+)$",
    re.M,
)
POWER = re.compile(r"\+([.\d]+) on a random (\d+)% of after-window paintings: .*share under 0.05 ([.\d]+)")
SETS = (
    ("Zerefos Table B1", "Zerefos et al.'s table (their scale)", ORANGE),
    ("Sunset skies", "Sunset skies", BLUE),
    ("Their painters' landscapes", "Their painters' landscapes", INK2),
)
FRIEDRICH = (
    ("Woman in front of the Setting Sun", "friedrich-woman-sunset.jpg"),
    ("Wanderer Looking over the Sea of Fog", "friedrich-wanderer.jpg"),
)


def sunsets() -> None:
    """Draw Zerefos's Table B1 log R/G by year and the after-minus-before sky colour per eruption."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True, gridspec_kw={"width_ratios": (1.3, 1)})
    ax = axs[0]
    rows = [(int(r["year"]), math.log(float(r["rg"]))) for r in csv.DictReader(open(f"{RES}/zerefos/table_b1.csv"))]
    after = [a for _, a, _ in EVENTS.values()]
    for lo, hi in after:
        ax.axvspan(lo - 0.5, hi + 0.5, color=ORANGE, alpha=0.12, lw=0)
    shown = [(y, v) for y, v in rows if 1760 <= y <= 1900]
    hit = [(y, v) for y, v in shown if any(lo <= y <= hi for lo, hi in after)]
    rest = [(y, v) for y, v in shown if (y, v) not in hit]
    ax.plot(*zip(*rest, strict=False), "o", color=INK2, ms=3, alpha=0.7, label="other years")
    ax.plot(*zip(*hit, strict=False), "D", color=ORANGE, ms=4, label="three years after an eruption")
    ax.set(xlabel="Year painted", ylabel="Painted sky ln(R/G)", xlim=(1760, 1900))
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("a  Zerefos et al. (2007), their own values", loc="left", fontsize=8, color=INK)
    ax = axs[1]
    est = list(csv.DictReader(open(f"{RES}/intervals.csv")))
    labels = [r["label"].replace(", stratified", "").replace("x 0.80", "× 0.80") for r in est]
    values = [float(r["est"]) for r in est]
    colours = [INK2] * (len(est) - 3) + [BLUE, BLUE, INK]
    ys = list(range(len(values)))[::-1]
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    for y, r, c in zip(ys, est, colours, strict=False):
        ax.plot([float(r["lo"]), float(r["hi"])], [y, y], color=c, lw=1.2)
        ax.plot(float(r["est"]), y, "s" if c == INK else "o", color=c, ms=4.5)
    ax.set_yticks(ys, labels=labels, fontsize=7.5)
    ax.set_xlabel("After minus before, ln(R/G)")
    ax.set_title("b  Shift after eruptions", loc="left", fontsize=8, color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_shift.{ext}")
    plt.close(fig)


def friedrich() -> None:
    """Draw two of Friedrich's paintings from Zerefos's table with their R/G."""
    table = {r["title"]: r for r in csv.DictReader(open(f"{RES}/zerefos/table_b1.csv"))}
    median = statistics.median(float(r["rg"]) for r in table.values())
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), constrained_layout=True, gridspec_kw={"width_ratios": (1.4, 0.8)})
    for ax, letter, (title, image) in zip(axs, "ab", FRIEDRICH, strict=False):
        row = table[title]
        ax.imshow(plt.imread(f"{RES}/art/{image}"))
        ax.set_axis_off()
        ax.set_anchor("N")
        rg = float(row["rg"])
        label = (
            f"{letter}  {row['year']} in Table B1, R/G {row['rg']} (ln {math.log(rg):.2f}); table median {median:.2f}"
        )
        ax.set_title(label, loc="left", fontsize=8, color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig2_friedrich.{ext}")
    plt.close(fig)


def _save(fig: plt.Figure, *, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


def explainer() -> None:
    """Draw how an eruption could redden a sunset and how a painting's sky becomes one number."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 5.4), constrained_layout=True, height_ratios=(1.1, 1))
    top.fill_between([0, 10], -0.6, 0, color="#e6e6e6", lw=0)
    top.plot([0, 10], [0, 0], color=INK2, lw=0.8)
    top.fill_between([0, 10], 3.0, 3.45, color=ORANGE, alpha=0.18, lw=0)
    top.text(
        5.0,
        3.6,
        "after an eruption: a thin haze high in the stratosphere, spread around the globe",
        ha="center",
        fontsize=7.5,
        color=ORANGE,
    )
    top.fill([0.4, 1.1, 1.8], [0, 0.9, 0], color=INK2, lw=0)
    top.annotate("", xy=(1.3, 2.95), xytext=(1.1, 1.0), arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.2})
    top.text(1.45, 1.9, "the eruption lifts\nsulphur gas and ash", fontsize=7.5, color=ORANGE, va="center")
    top.plot(9.3, 0.0, "o", color="#e8a33d", ms=16, zorder=3)
    top.text(9.3, -0.45, "setting sun", ha="center", va="top", fontsize=7.5, color=INK2)
    top.plot(4.2, 0.12, "o", color=INK, ms=6)
    top.text(4.2, -0.15, "painter", ha="center", va="top", fontsize=7.5, color=INK)
    top.annotate(
        "", xy=(4.35, 0.3), xytext=(9.0, 3.2), arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.0, "ls": "--"}
    )
    top.annotate("", xy=(4.35, 0.18), xytext=(8.95, 0.18), arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.0})
    top.text(
        6.6,
        0.32,
        "low sunlight crosses a long path of air:\nblue and green are scattered away, red is left",
        ha="center",
        va="bottom",
        fontsize=7,
        color=INK2,
    )
    top.text(
        8.3,
        1.5,
        "light scattered by the haze\ncan add a red glow to the\nsky after sunset",
        ha="center",
        va="center",
        fontsize=7.5,
        color=ORANGE,
    )
    top.set_xlim(0, 10)
    top.set_ylim(-0.95, 3.9)
    top.axis("off")
    top.set_title("a  Why an eruption could redden a sunset (not to scale)", loc="left", fontsize=8, color=INK)
    sky = [[(0.62 + 0.33 * f, 0.75 - 0.1 * f, 0.88 - 0.48 * f)] for f in np.linspace(0, 1, 10)]
    bottom.imshow(sky, extent=(0.2, 2.6, 1.3, 3.6), aspect="auto", zorder=1)
    bottom.fill_between([0.2, 2.6], 0.5, 1.3, color="#7d8a5c", lw=0, zorder=1)
    bottom.fill([0.2, 1.0, 1.7, 2.6, 2.6, 0.2], [1.3, 1.75, 1.45, 1.6, 1.3, 1.3], color="#7d8a5c", lw=0, zorder=2)
    bottom.add_patch(plt.Rectangle((0.2, 0.5), 2.4, 3.1, fill=False, ec=INK, lw=1.2, zorder=3))
    bottom.plot(
        [0.25, 1.0, 1.7, 2.55, 2.55, 0.25, 0.25],
        [1.38, 1.83, 1.53, 1.68, 3.55, 3.55, 1.38],
        color=BLUE,
        lw=1.2,
        ls="--",
        zorder=4,
    )
    bottom.text(1.4, 0.3, "a landscape painting", ha="center", va="top", fontsize=7.5, color=INK)
    bottom.text(1.4, 3.8, "an image model finds the sky", ha="center", fontsize=7.5, color=BLUE)
    steps = (
        (4.6, "Each sky pixel's red\ndivided by its green;\nthe middle value is\nthe painting's colour"),
        (7.75, "Each painter's skies in\nthe three years after\nan eruption, against\ntheir skies at other times"),
    )
    for x, text in steps:
        bottom.text(
            x,
            2.1,
            text,
            ha="center",
            va="center",
            fontsize=7.5,
            color=INK,
            linespacing=1.3,
            bbox={"boxstyle": "round,pad=0.5", "fc": "white", "ec": INK2, "lw": 1.0},
        )
    for x0, x1 in ((2.75, 3.4), (5.85, 6.35)):
        bottom.annotate("", xy=(x1, 2.1), xytext=(x0, 2.1), arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.0})
    bottom.text(
        7.75,
        0.55,
        "comparing a painter with themselves\ncancels a steady drift in palette",
        ha="center",
        va="center",
        fontsize=7,
        color=INK2,
    )
    bottom.set_xlim(0, 10)
    bottom.set_ylim(0, 4.1)
    bottom.axis("off")
    bottom.set_title("b  How a painted sky becomes a number", loc="left", fontsize=8, color=INK)
    _save(fig, name="post_explainer")


def post() -> None:
    """Draw the Substack post's per-eruption shifts, after-window counts and detection power from the logs."""
    rows: dict[str, list[tuple[int, int, float]]] = {}
    for key, after, before, diff in STRATA.findall(open(f"{RES}/referee_strata.log").read()):
        rows.setdefault(key, []).append((int(after), int(before), float(diff)))
    names = list(EVENTS)
    fig, ax = plt.subplots(figsize=(5.0, 3.0), constrained_layout=True)
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    for j, (key, _label, c) in enumerate(SETS):
        for i, (_a, _b, d) in enumerate(rows[key]):
            ax.plot(d, i + (j - 1) * 0.22, "o", color=c, ms=5)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel("After minus before, ln(R/G)")
    for j, (_key, label, c) in enumerate(SETS):
        ax.text(0.99, 0.30 - j * 0.09, label, transform=ax.transAxes, ha="right", fontsize=7.5, color=c)
    _save(fig, name="post_strata")

    fig, ax = plt.subplots(figsize=(5.0, 2.8), constrained_layout=True)
    width = 0.27
    for j, (key, label, c) in enumerate(SETS):
        counts = [a for a, _b, _d in rows[key]]
        ax.barh([i + (j - 1) * width for i in range(len(counts))], counts, height=width, color=c)
        ax.text(0.99, 0.30 - j * 0.09, label, transform=ax.transAxes, ha="right", fontsize=7.5, color=c)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel("Paintings in the three years after the eruption")
    _save(fig, name="post_counts")

    found: dict[int, list[tuple[float, float]]] = {}
    for size, share, hit in POWER.findall(open(f"{RES}/referee_power.log").read()):
        found.setdefault(int(share), []).append((float(size), 100 * float(hit)))
    fig, ax = plt.subplots(figsize=(5.0, 2.6), constrained_layout=True)
    for (share, pts), c in zip(sorted(found.items()), (ORANGE, BLUE), strict=True):
        xs, ys = zip(*pts, strict=True)
        ax.plot(xs, ys, "o-", color=c, ms=5)
        ax.text(
            0.98,
            0.32 - 0.09 * (share // 50),
            f"{share}% of after-window paintings reddened",
            transform=ax.transAxes,
            ha="right",
            fontsize=7.5,
            color=c,
        )
    ax.set_xticks([0.02, 0.05, 0.1], ["0.02", "0.05", "0.10"])
    ax.set_xlim(0.0, 0.11)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Reddening added, ln(R/G)")
    ax.set_ylabel("Simulations detecting it (%)")
    _save(fig, name="post_power")


if __name__ == "__main__":
    figstyle.apply()
    sunsets()
    friedrich()
    explainer()
    post()
