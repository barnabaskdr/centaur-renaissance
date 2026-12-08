"""Draw the paper's figure into out/fig/: next-child slope per census beside its district shuffle
(district_cluster_checks, sibship_clustering). Needs the plots group; run with lab.py run baby-sex-coin-flip
sibling_sex.report.figures."""

import json
import os

import matplotlib.pyplot as plt
from probe_common import figstyle

OUT = "out/fig"
STORE = "out"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
# IPUMS extract per census and its transcriber; 1900 and 1910 are the HISTID re-extracts keyed by state and district
CENSUSES = (
    ("1850", "00011", "LDS"),
    ("1860", "00012", "Ancestry"),
    ("1870", "00013", "Ancestry"),
    ("1880", "00003", "LDS"),
    ("1900", "00017", "Ancestry"),
    ("1910", "00018", "Ancestry"),
    ("1920", "00009", "Ancestry"),
    ("1930", "00007", "Ancestry"),
    ("1940", "00008", "Ancestry"),
    ("1950", "00016", "Ancestry"),
)
SERIES = (
    ("", -0.16, BLUE, "o", "Observed"),
    ("_shuffled", 0.16, ORANGE, "D", "Sexes shuffled in district (county pre-1880)"),
)


def slopes() -> None:
    """Draw the observed and district-shuffled next-child slopes per census."""
    fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
    for i, (_year, n, keyer) in enumerate(CENSUSES):
        for suffix, dx, colour, marker, name in SERIES:
            with open(f"{STORE}/sibs_usa_{n}_max12{suffix}.json") as fh:
                d = json.load(fh)
            lo, hi = d["ci95"]["beta"]
            if not suffix:
                with open(f"{STORE}/referee_usa_{n}.json") as fh:
                    _, lo, hi = json.load(fh)["cluster_ci95"]["beta"]
            face = colour if keyer == "Ancestry" else "white"
            ax.plot([i + dx, i + dx], [lo, hi], color=colour, lw=1.2)
            ax.plot(
                i + dx,
                d["point"]["beta"],
                marker,
                color=colour,
                mfc=face,
                mew=1.2,
                ms=4.5,
                label=name if i == 1 else None,
            )
    ax.axhline(0, color=INK2, lw=0.5)
    ax.axvline(3.5, color=INK2, lw=0.5, ls=":")
    ax.text(3.5, ax.get_ylim()[1], "no 1890", ha="center", va="top", fontsize=7.5, color=INK, backgroundcolor="white")
    ax.set_xticks(range(len(CENSUSES)), labels=[f"{y}\n{k}" for y, _, k in CENSUSES])
    ax.set_ylabel("Change in P(next child is a boy)\nper unit of older siblings' boy share")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.text(
        0.99,
        0.97,
        "Hollow markers: transcribed by LDS volunteers",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color=INK,
    )
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_slopes.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    slopes()
