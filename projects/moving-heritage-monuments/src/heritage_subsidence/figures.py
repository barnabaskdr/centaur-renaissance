"""Draw the note's figure into out/fig/: for each register, the share of buildings sinking faster than their
surroundings by at least a given rate (the *_relative.csv files), beside random covered cells and density-matched
unlisted buildings (referee_checks matched's out/curves_*.csv). Run from the probe folder:
uv run python -m heritage_subsidence.figures"""

import csv
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from probe_common import figstyle

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
LINE = re.compile(r"flag line \(0\.5 percentile of null\) (-[\d.]+) mm/yr; flagged (\d+)")
COUNTRIES = (("Hungary", "out/hungary_monuments_relative.csv", "out/relative.txt", "hu"),
             ("Netherlands", "out/netherlands_monuments_relative.csv", "out/relative_nl.txt", "nl"),
             ("England", "out/england_monuments_relative.csv", "out/relative_en.txt", "en"))  # fmt: skip
CHANCE = 0.005  # the frozen flag rate: the background's 0.5th percentile


def tails() -> None:
    """Draw each register's share of buildings sinking faster than a rate, beside both controls."""
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True, constrained_layout=True)
    for ax, (name, path, log, key) in zip(axs, COUNTRIES, strict=True):
        with open(path) as fh:
            rel = np.sort([float(r["rel"]) for r in csv.DictReader(fh) if r["rel"]])
        with open(log) as fh:
            line_text, flagged_text = LINE.findall(fh.read())[0]
        line, flagged = float(line_text), int(flagged_text)
        share = np.arange(1, len(rel) + 1) / len(rel)
        ax.step(rel, share, where="post", color=BLUE, lw=1.4, label="Protected buildings")
        with open(f"out/curves_{key}.csv") as fh:
            curves = list(csv.DictReader(fh))
        for kind, colour, label in (("background", ORANGE, "Random covered cells"),
                                    ("unlisted", INK2, "Other buildings, density-matched")):  # fmt: skip
            rows = sorted((float(r["rel"]), float(r["weight"])) for r in curves if r["kind"] == kind)
            w = np.cumsum([x[1] for x in rows])
            ax.step([x[0] for x in rows], w / w[-1], where="post", color=colour, lw=1.0, label=label)
        ax.plot(line, CHANCE, "D", color=ORANGE, ms=4)
        ax.axvline(line, color=INK2, lw=0.8, ls="--")
        ax.set_title(f"{name}: {flagged} of {len(rel):,} flagged", loc="left", fontsize=8, color=INK)
        ax.set_yscale("log")
        ax.set_xlim(-25, 0)
        ax.set_xlabel("Relative vertical velocity (mm/yr)")
    axs[0].set_ylabel("Share sinking at least this fast")
    axs[0].set_ylim(1e-5, 1)
    axs[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_tails.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    tails()
