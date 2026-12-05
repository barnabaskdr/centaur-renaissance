"""Draw the note's figures into out/fig/: the tested summers of the four primary regions on local oak (fig1_summers,
read from dl/ by lowland_difference_test's loaders), and memory-minus-placebo slopes against both benchmarks
(fig2_benchmarks, from memory_diff.txt, memory_lowcountries.txt, memory_hungary.txt and memory_lowland.txt).
Needs the plots group."""

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from probe_common import figstyle

from weather_memory.core.lowland_difference_test import PRIMARY, SITE, index
from weather_memory.core.lowland_oak_sizes import size
from weather_memory.core.memory_window_test import CAP, NOTABLE, gaps

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
REGIONS = (("CZ", "Czech lands"), ("DE", "Germany"), ("HU", "Carpathian Basin"), ("LC", "Low Countries"),
           ("CH", "Switzerland"))  # fmt: skip
EST = re.compile(
    r"memory minus placebo ([-+][\d.]+) \(95% CI ([-+][\d.]+) to ([-+][\d.]+)\), block-permutation p ([\d.]+)"
)
MIN_CI = 19


def _read(path: str, *, reported: bool = False) -> dict[str, tuple[float, float, float, int, float]]:
    out = {}
    for ln in open(path):
        head = re.match(r"^(\w\w)(?: \(\w+(, reported only)?\))?: (?:n (\d+)|.*?tested (\d+))", ln)
        est = EST.search(ln)
        if head and est and (reported or not head.group(2)) and "any" not in ln.split(":")[0]:
            n = int(head.group(3) or head.group(4))
            v, lo, hi, p = (float(x) for x in est.groups())
            out[head.group(1)] = (v, lo, hi, n, p)
    return out


def _tested(region: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dl = Path("dl")
    g = index(dl=dl, region=region).merge(size(dl=dl, code=SITE[region]), on="year").sort_values("year")
    coef = np.polyfit(g["z"], g["index"], 3)
    g = g.assign(sr=np.sign(g["z"]) * (g["index"] - np.polyval(coef, g["z"])))
    lo_y, hi_y = int(g["year"].min()) + CAP, int(g["year"].max()) - CAP
    t = g[(g["year"] >= lo_y) & (g["year"] <= hi_y) & (g["z"].abs() >= NOTABLE)].reset_index(drop=True)
    zs = g[["year", "month", "z"]]
    return gaps(t, z_all=zs, future=False), gaps(t, z_all=zs, future=True), t["sr"].to_numpy()


def summers() -> None:
    """Draw each primary region's tested summers against their memory and placebo gaps."""
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True, constrained_layout=True)
    names = dict(REGIONS)
    for col, region in enumerate(PRIMARY):
        memory, placebo, sr = _tested(region)
        for row, (gap, colour, label) in enumerate(((memory, BLUE, "Memory"), (placebo, ORANGE, "Placebo"))):
            ax = axs[row, col]
            jitter = gap * np.exp(np.random.default_rng(col).uniform(-0.06, 0.06, len(gap)))
            cut = gap >= CAP
            ax.plot(jitter[~cut], sr[~cut], "o", color=colour, ms=3, alpha=0.6, mec="none")
            ax.plot(jitter[cut], sr[cut], "o", mfc="none", mec=colour, ms=3, mew=0.6, alpha=0.8)
            b = np.polyfit(np.log(gap), sr, 1)
            xs = np.array([1, CAP])
            ax.plot(xs, np.polyval(b, np.log(xs)), color=INK, lw=1.2)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10, 20], labels=["1", "2", "5", "10", "20"])
            ax.minorticks_off()
            if row == 0:
                ax.set_title(f"{names[region]} ({len(sr)})", loc="left", fontsize=7.5, color=INK)
            if col == 0:
                ax.set_ylabel(f"{label}: rating error\n(index units)", fontsize=7)
    fig.supxlabel("Years since the last (memory) or to the next (placebo) comparable summer, log scale", fontsize=7.5)
    _save(fig, name="fig1_summers")


def _save(fig, *, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)


def benchmarks() -> None:
    """Draw memory-minus-placebo slopes per region against the Alpine and local oak benchmarks."""
    alpine = {**_read("out/memory_diff.txt"), **_read("out/memory_lowcountries.txt"), **_read("out/memory_hungary.txt")}
    oak = _read("out/memory_lowland.txt", reported=True)
    fig, ax = plt.subplots(figsize=(3.4, 2.7), constrained_layout=True)
    for i, (code, _) in enumerate(REGIONS):
        y = len(REGIONS) - 1 - i
        for dy, data, colour, marker, label in ((0.15, alpine, ORANGE, "D", "Alpine tree rings"),
                                                (-0.15, oak, BLUE, "o", "Local oak δ¹⁸O")):  # fmt: skip
            if code not in data:
                continue
            v, lo, hi, n, _ = data[code]
            if n >= MIN_CI:
                ax.plot([lo, hi], [y + dy, y + dy], color=colour, lw=1.2)
            ax.plot(v, y + dy, marker, color=colour, ms=4, label=label if i == 0 else None)
            if n < MIN_CI and dy < 0:
                ax.annotate("no interval:\nunder 19 summers", (v, y + dy), xytext=(8, -2), textcoords="offset points",
                            fontsize=6.5, color=INK2, va="center")  # fmt: skip
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    ax.set_yticks(range(len(REGIONS)), labels=[r[1] for r in REGIONS[::-1]])
    ax.set_xlim(-1.0, 1.4)
    ax.set_xlabel("Memory minus placebo slope of rating error\n(index units per log year)")
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, handletextpad=0.2)
    _save(fig, name="fig2_benchmarks")


if __name__ == "__main__":
    figstyle.apply()
    summers()
    benchmarks()
