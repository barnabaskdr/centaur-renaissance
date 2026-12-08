"""Draw the note's figures into out/fig/ from logged outputs: Zerefos et al. 2007's Table B1 log R/G by year and the
after-minus-before sky colour per eruption (intervals.csv); two of Friedrich's paintings with their R/G.
Arguments: none   (run with lab.py run volcanic-skies-in-paintings painted_skies.figures)"""

import csv
import math
import os
import statistics

import matplotlib.pyplot as plt
from probe_common import figstyle

from painted_skies.eruptions.pooled_eruptions import EVENTS

RES = "out"
OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
FRIEDRICH = (
    ("Woman in front of the Setting Sun", "friedrich-woman-sunset.jpg"),
    ("Wanderer Looking over the Sea of Fog", "friedrich-wanderer.jpg"),
)


def sunsets() -> None:
    """Draw Zerefos's Table B1 log R/G by year and the after-minus-before sky colour per eruption."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True, gridspec_kw={"width_ratios": (1.3, 1)})
    ax = axs[0]
    with open(f"{RES}/zerefos/table_b1.csv") as fh:
        rows = [(int(r["year"]), math.log(float(r["rg"]))) for r in csv.DictReader(fh)]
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
    with open(f"{RES}/intervals.csv") as fh:
        est = list(csv.DictReader(fh))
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
    with open(f"{RES}/zerefos/table_b1.csv") as fh:
        table = {r["title"]: r for r in csv.DictReader(fh)}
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


if __name__ == "__main__":
    figstyle.apply()
    sunsets()
    friedrich()
