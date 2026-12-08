"""Draw the paper's figure into out/fig/ from catalogue.py's out/catalogue.csv: (a) each culprit's own eclipse depth
against the KOI's catalogue depth, (b) culprit depth against odd-even difference, with the follow-up signals marked.
Run from this folder: uv run python -m culprit_census.figures"""

import csv
import os

import matplotlib.pyplot as plt
from probe_common import figstyle

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
ODD_EVEN_LINE = 6.7  # the confirmed planets' 99th percentile, from the paper's Section 4.2
NEIGHBOUR_LINE = 8.45  # the control neighbours' 99th percentile, from referee_rechecks.py summary
DEEP_PPM = 50_000


def culprits() -> None:
    """Plot each kept culprit's depth against its KOI's depth and write the culprit figure."""
    with open("out/catalogue.csv") as fh:
        rows = list(csv.DictReader(fh))
    kept = [r for r in rows if r["flag_leak"] == r["flag_off_ephemeris"] == r["flag_contradicted"] == "0"]
    groups = (
        ("other culprits", [r for r in kept if r["planet_sized_vetting"] != "candidate"], BLUE, "o", 3),
        ("planet-like, for follow-up", [r for r in kept if r["planet_sized_vetting"] == "candidate"], ORANGE, "D", 4),
    )
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2), constrained_layout=True)
    for label, rs, colour, marker, ms in groups:
        d = [float(r["culprit_depth_ppm"]) for r in rs]
        axs[0].plot(
            [float(r["koi_depth_ppm"]) for r in rs],
            d,
            marker,
            color=colour,
            ms=ms,
            alpha=0.8,
            lw=0,
            label=f"{label} ({len(rs)})",
        )
        oe = [(float(r["odd_even_sigma"]), float(r["culprit_depth_ppm"])) for r in rs if r["odd_even_sigma"]]
        axs[1].plot([o for o, _ in oe], [x for _, x in oe], marker, color=colour, ms=ms, alpha=0.8, lw=0)
    lim = (10, 1e6)
    axs[0].plot(lim, lim, color=INK2, lw=0.8, ls="--")
    axs[0].annotate("equal depth", (2e4, 1.4e4), fontsize=7.5, color=INK, rotation=40)
    axs[0].set(
        xscale="log",
        yscale="log",
        xlim=(10, 1e5),
        ylim=lim,
        xlabel="KOI depth in the catalogue (ppm)",
        ylabel="Culprit's own eclipse depth (ppm)",
    )
    axs[0].legend(frameon=False, fontsize=7, loc="lower right")
    axs[0].set_title("a  Depth on the culprit and on the KOI", loc="left", fontsize=8, color=INK)
    axs[1].axvline(ODD_EVEN_LINE, color=INK2, lw=0.8, ls="--")
    axs[1].axhline(DEEP_PPM, color=INK2, lw=0.8, ls=":")
    axs[1].annotate("6.7σ", (ODD_EVEN_LINE / 1.1, 20), fontsize=7.5, color=INK, ha="right")
    axs[1].axvline(NEIGHBOUR_LINE, color=INK2, lw=0.8, ls="-.")
    axs[1].annotate("8.45σ", (NEIGHBOUR_LINE * 1.1, 60), fontsize=7.5, color=INK)
    axs[1].annotate("5% deep", (250, DEEP_PPM * 1.15), fontsize=7.5, color=INK)
    axs[1].set_xscale("symlog", linthresh=1)  # linear below 1σ, so differences near zero are drawn where they fall
    top = max(float(r["odd_even_sigma"]) for r in kept if r["odd_even_sigma"])
    axs[1].set(
        xlim=(-0.3, top * 1.5),
        yscale="log",
        ylim=lim,
        xlabel="Odd-even depth difference (σ)",
        ylabel="Culprit's own eclipse depth (ppm)",
    )
    axs[1].set_title("b  Binary signatures", loc="left", fontsize=8, color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_culprits.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    culprits()
