"""Draw the paper's figure into out/fig/: each leader's strict and broad hijacked-victimhood shares with Wilson 95%
intervals and Trump's terms apart, read from the frozen label files as referee.py's census reads them.
Run from the probe folder: uv run python -m hijacked_victimhood.figures"""

import os

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from probe_common import figstyle

from hijacked_victimhood.checks.referee import _census, _wilson

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


def shares() -> None:
    """Plot each leader's strict and broad shares with Wilson intervals into out/fig/."""
    census = _census()
    trump = census.pop("Trump")
    groups = {
        "Orbán": census.pop("Orbán"),
        "Trump, first term": [r for r in trump if r["date"] < "2022"],
        "Trump, 2025": [r for r in trump if r["date"] >= "2025"],
        **census,
    }
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    for i, rows in enumerate(groups.values()):
        y, n = len(groups) - 1 - i, len(rows)
        for book, dy, colour, mark, label in (
            ("broad", 0.13, ORANGE, "D", "Broad codebook"),
            ("strict", -0.13, BLUE, "o", "Strict codebook"),
        ):
            k = sum(r[book] for r in rows)
            lo, hi = _wilson(k, n=n)
            ax.plot([lo, hi], [y + dy] * 2, color=colour, lw=1.2)
            ax.plot(k / n, y + dy, mark, color=colour, ms=4, label=label if i == 0 else None)
    ax.set_yticks(range(len(groups)), labels=[f"{g} ({len(r)})" for g, r in list(groups.items())[::-1]])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Speeches coded hijacked victimhood")
    ax.legend(frameon=False, fontsize=7, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_shares.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    shares()
