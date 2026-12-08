"""Draw the note's figure from the weak-flare held-out test into out/fig/: each scored flare's and null's egression
ratio (weak_flare_test.py's score.log) at the frozen threshold, with a flare and its own null joined where both scored.
Run from the probe folder: uv run --frozen --group plots python -m sunquake_census.figures"""

import os
import re

import matplotlib.pyplot as plt
from probe_common import figstyle

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
SCORE = "out/h1/weak/score.log"  # weak_flare_test.py score, via h1.py pull
THRESHOLD = 1.7606  # weak_flare_test.py's THRESHOLD, the highest of the 20 development nulls on flare-centred maps


def weak() -> None:
    """Plot each weak-flare flare and null score against the frozen threshold."""
    pat = re.compile(r"^(flare|null)\s+(\d{8}_\d{4})\s+(?:[MX][\d.]+\s+)?([\d.]+)")
    vals: dict[str, dict[str, float]] = {"flare": {}, "null": {}}
    with open(SCORE) as fh:
        for ln in fh:
            if m := pat.match(ln):
                vals[m[1]][m[2]] = float(m[3])
    fig, ax = plt.subplots(figsize=(3.4, 3.0), constrained_layout=True)
    ids = sorted(set(vals["flare"]) | set(vals["null"]), key=lambda e: vals["flare"].get(e, vals["null"].get(e, 0)))
    dx = {eid: (i / max(len(ids) - 1, 1) - 0.5) * 0.3 for i, eid in enumerate(ids)}  # by flare value, so no point hides
    for eid in set(vals["flare"]) & set(vals["null"]):
        ax.plot([dx[eid], 1 + dx[eid]], [vals["flare"][eid], vals["null"][eid]], color=INK2, lw=0.6, alpha=0.6)
    for x, side, mark, colour in ((0, "flare", "o", BLUE), (1, "null", "D", ORANGE)):
        ax.plot([x + dx[e] for e in vals[side]], list(vals[side].values()), mark, color=colour, ms=4, ls="none",
                alpha=0.85)  # fmt: skip
    ax.axhline(THRESHOLD, color=INK, lw=0.8, ls="--")
    ax.annotate(f"threshold {THRESHOLD:.2f}", (1.95, THRESHOLD), xytext=(0, 3), textcoords="offset points",
                ha="right", fontsize=7.5, color=INK)  # fmt: skip
    ax.set_xticks([0, 1], labels=["Flares below M4.7", "Quiet nulls"])
    ax.set_xlim(-0.5, 2.0)
    ax.set_ylabel("Egression power / pre-onset level")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_weak.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    weak()
