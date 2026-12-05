"""The house style every Science figure is drawn in: plain axes, direct labels, colour-blind-safe Okabe-Ito colours.

Call `apply()` before drawing. Label series beside their data (`label_at`) rather than in a legend box, title panels
on the left, and keep the ink to the data: no frames, grids or boxes a reader must look past."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

INK, INK2, FAINT = "#191919", "#666666", "#b3b3b3"
# Okabe-Ito, ordered so the first pair stays apart in every common colour-vision deficiency.
BLUE, ORANGE, GREEN, PINK, SKY, YELLOW = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"


def apply() -> None:
    """Set matplotlib's defaults to the house style."""
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.titlelocation": "left",
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN, PINK, SKY, YELLOW]),
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
            "lines.linewidth": 1.2,
            "lines.markeredgewidth": 0,
            "scatter.edgecolors": "none",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def label_at(ax: Axes, x: float, y: float, text: str, colour: str, ha: str = "left") -> None:
    """Write a series' name beside its data, in its colour, in place of a legend entry."""
    ax.annotate(text, (x, y), xytext=({"left": 4, "right": -4}.get(ha, 0), 0), textcoords="offset points", ha=ha, va="center",
                color=colour, fontsize=7.5)  # fmt: skip
