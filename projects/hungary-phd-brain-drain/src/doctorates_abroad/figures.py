"""Draw the note's figure into out/fig/ from training_split.py's logged output (out/split.log): (a) share abroad by
degree band for each pre-doctoral training group with Wilson intervals, (b) records with an employer by band and group.
Arguments: none   (run with lab.py run hungary-phd-brain-drain doctorates_abroad.figures)"""

import os
import re

import matplotlib.pyplot as plt
from probe_common import figstyle

OUT = "out/fig"
INK, INK2 = "#191919", "#666666"
# Okabe–Ito dark blue, light grey and orange, distinct in lightness for greyscale print.
GROUPS = (
    ("HU", "trained in Hungary", "#0072B2", "o"),
    ("NONE", "none listed", "#BBBBBB", "s"),
    ("ABROAD", "trained abroad only", "#E69F00", "D"),
)
ROW = re.compile(r"^\s+(\d{4})–(\d{4})\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%–([\d.]+)%")


def _bands() -> dict[str, list[tuple[str, int, float, float, float]]]:
    rows: dict[str, list[tuple[str, int, float, float, float]]] = {}
    group = ""
    with open("out/split.log") as fh:
        for ln in fh:
            if m := re.match(r"^(\w+): \d+ with an employer", ln):
                group = m.group(1)
            elif m := ROW.match(ln):
                band = f"{m.group(1)}–{m.group(2)[2:]}"
                p, lo, hi = (float(m.group(i)) / 100 for i in (5, 6, 7))
                rows.setdefault(group, []).append((band, int(m.group(3)), p, lo, hi))
    return rows


def split() -> None:
    """Draw the share abroad and records with an employer by band and training group from out/split.log."""
    rows = _bands()
    bands = [r[0] for r in rows["HU"]]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    for g, (key, label, colour, marker) in enumerate(GROUPS):
        x = [i + (g - 1) * 0.18 for i in range(len(bands))]
        for xi, (_, _, p, lo, hi) in zip(x, rows[key], strict=False):  # noqa: B007 - keeps the moved syntax tree
            axs[0].plot([xi, xi], [lo, hi], color=colour, lw=1.1)
        axs[0].plot(x, [r[2] for r in rows[key]], marker, color=colour, ms=4, lw=0, label=label)
    axs[0].set_xticks(range(len(bands)), labels=bands)
    axs[0].set(ylim=(0, 1), xlabel="Year of the Hungarian doctorate", ylabel="Share working abroad")
    axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    axs[0].set_title("a  Share abroad (95% intervals)", loc="left", fontsize=8, color=INK)
    bottom = [0] * len(bands)
    for key, label, colour, _ in GROUPS:
        n = [r[1] for r in rows[key]]
        axs[1].bar(range(len(bands)), n, bottom=bottom, color=colour, width=0.7, edgecolor="white", lw=1, label=label)
        bottom = [b + v for b, v in zip(bottom, n, strict=False)]
    axs[1].set_xticks(range(len(bands)), labels=bands)
    handles, labels = axs[1].get_legend_handles_labels()
    axs[1].legend(handles[::-1], labels[::-1], frameon=False, fontsize=7, loc="upper left")
    axs[1].set(xlabel="Year of the Hungarian doctorate", ylabel="Records with an employer")
    axs[1].set_title("b  Records by pre-doctoral training", loc="left", fontsize=8, color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_split.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    split()
