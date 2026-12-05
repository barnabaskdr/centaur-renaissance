"""Draw the Substack post's figures from the probe's downloads and logs into out/fig/.

Run from the probe folder through lab.py: the Czech summers come from dl/ through the frozen loaders, the checks from
out/referee_*.log. Prints each figure's numbers so the post can be checked against them."""

import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from probe_common import figstyle
from probe_common.figstyle import BLUE, FAINT, GREEN, INK, INK2, ORANGE

from weather_memory.core.lowland_difference_test import index
from weather_memory.core.lowland_oak_sizes import size
from weather_memory.core.memory_window_test import CAP, NOTABLE, gaps

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend is set first

DL, OUT, FIG = Path("dl"), Path("out"), Path("out/fig")
REGIONS = {"CH": "Switzerland", "CZ": "Czech lands", "DE": "Germany", "LC": "Low Countries"}
ROWS = [
    ("CH Alpine", "Switzerland"),
    ("CZ Alpine", "Czech lands"),
    ("DE Alpine", "Germany"),
    ("LC Alpine", "Low Countries"),
    ("CH Czech oak", "Switzerland"),
    ("CZ Czech oak", "Czech lands"),
    ("DE Czech oak", "Germany"),
]


def _czech() -> pd.DataFrame:
    g = index(dl=DL, region="CZ").merge(size(dl=DL, code="Cze"), on="year").sort_values("year").reset_index(drop=True)
    lo, hi = int(g["year"].min()) + CAP, int(g["year"].max()) - CAP
    g["tested"] = (g["year"] >= lo) & (g["year"] <= hi) & (g["z"].abs() >= NOTABLE)
    return g


def hero() -> None:
    """Draw 1500-1854 Czech summers twice: as the chroniclers' index and as the oaks' δ18O."""
    g = _czech()
    yr = g["year"].to_numpy()
    fig, (top, low) = plt.subplots(2, 1, figsize=(9.0, 4.4), sharex=True, layout="constrained")
    ix = g["index"].to_numpy()
    top.bar(yr, ix, width=1.0, color=np.where(ix > 0, ORANGE, BLUE), lw=0)
    top.set_ylim(-3.2, 3.2)
    top.set_yticks([-3, 0, 3], ["−3 cold", "0", "+3 hot"])
    top.set_title("What the written sources say: Czech summer index, scored from chronicles, letters and diaries")
    z = g["z"].to_numpy()
    colour = np.where(~g["tested"].to_numpy(), FAINT, np.where(z > 0, ORANGE, BLUE))
    low.bar(yr, z, width=1.0, color=colour, lw=0)
    low.set_ylim(-3.6, 3.6)
    low.set_yticks([-3, 0, 3], ["−3 sd", "0", "+3 sd"])
    low.set_title("What the oaks recorded: Czech oak δ¹⁸O, coloured where a summer was tested")
    low.set_xlim(1495, 1860)
    for ax in (top, low):
        ax.axhline(0, color=INK2, lw=0.5)
    fig.savefig(FIG / "hero_czech_summers.png")
    plt.close(fig)
    print(f"hero: {len(g)} Czech summers {yr.min()}-{yr.max()} with index and oak, {int(g['tested'].sum())} tested")


def idea() -> None:
    """Sketch the idea under test: a hot summer after a long quiet run, written up as hotter than the trees say."""
    fig, ax = plt.subplots(figsize=(7.0, 3.7), layout="constrained")
    n = 14
    rows = (
        (2.35, 10, "A hot summer soon after another", False),
        (0.55, None, "A hot summer after a long quiet run", True),
    )
    for y, prev, label, over in rows:
        ax.text(0, y + 0.78, label, fontsize=8, color=INK, weight="bold")
        for i in range(n):
            hot = i in (prev, n - 1)
            ax.add_patch(Rectangle((i * 0.42, y), 0.34, 0.5, color=ORANGE if hot else FAINT, lw=0))
        start = prev * 0.42 + 0.17 if prev is not None else 0.0
        ax.annotate(
            "",
            xy=((n - 1) * 0.42 + 0.17, y - 0.12),
            xytext=(start, y - 0.12),
            arrowprops={"arrowstyle": "<->", "color": INK2, "lw": 0.8, "ls": "-" if prev else (0, (2, 2))},
        )
        gap = "short memory gap" if prev else "long memory gap: no summer as hot in living memory"
        ax.text(start if prev else 0, y - 0.3, gap, fontsize=7.5, color=INK2, va="top")
        for j, (h, colour, who) in enumerate(
            ((1.0 if not over else 1.45, ORANGE, "written\nscore"), (1.0, GREEN, "tree\nrings"))
        ):
            x = 6.55 + j * 0.62
            ax.add_patch(Rectangle((x, y - 0.25), 0.42, h * 0.75, color=colour, lw=0))
            ax.text(x + 0.21, y - 0.32, who, fontsize=7, color=colour, ha="center", va="top")
        if over:
            ax.text(7.85, y + 0.62, "rated hotter\nthan it was?", fontsize=7.5, color=ORANGE, va="center")
        else:
            ax.text(7.85, y + 0.25, "they agree", fontsize=7.5, color=INK2, va="center")
    ax.text(0, -0.5, "Each square is one summer, oldest on the left; orange ones are hot.", fontsize=7.5, color=INK2)
    ax.set_xlim(-0.2, 9.1)
    ax.set_ylim(-0.6, 3.4)
    ax.set_axis_off()
    ax.set_title("The idea tested: does a long quiet run make the next hot summer look hotter on paper?")
    fig.savefig(FIG / "idea_memory.png")
    plt.close(fig)
    print("idea: schematic, no data")


def explainer() -> None:
    """Draw one tested hot summer with its memory gap back and its placebo gap forward."""
    g = _czech()
    t = g[g["tested"]].reset_index(drop=True)
    zs = g[["year", "month", "z"]]
    t["mem"], t["pla"] = gaps(t, z_all=zs, future=False), gaps(t, z_all=zs, future=True)
    pick = t[(t["z"] > 0) & (t["mem"] >= 8) & (t["mem"] < CAP) & (t["pla"] <= 6)].sort_values("z").iloc[-1]
    year, z, mem, pla = int(pick["year"]), float(pick["z"]), int(pick["mem"]), int(pick["pla"])
    before, after = year - mem, year + pla
    w = g[(g["year"] >= before - 6) & (g["year"] <= after + 6)]
    fig, ax = plt.subplots(figsize=(7.0, 3.4), layout="constrained")
    marked = {before: INK2, year: ORANGE, after: INK2}
    ax.bar(w["year"], w["z"], width=0.8, color=[marked.get(int(y), FAINT) for y in w["year"]], lw=0)
    ax.axhline(z, color=ORANGE, lw=0.7, ls=(0, (3, 3)))
    ax.axhline(0, color=INK2, lw=0.5)
    top = float(w["z"].max()) + 0.55
    for a, b, text in ((before, year, f"{mem} years back: memory gap"), (year, after, f"{pla} years on: placebo")):
        ax.annotate(
            "", xy=(b - 0.1, top), xytext=(a + 0.1, top), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.8}
        )
        ax.text((a + b) / 2, top + 0.15, text, ha="center", fontsize=7.5, color=INK)
    ax.text(year, z + 0.08, f"{year}", ha="center", va="bottom", fontsize=7.5, color=ORANGE)
    ax.set_ylim(min(-2.0, float(w["z"].min()) - 0.2), top + 0.6)
    ax.set_ylabel("Czech oak δ¹⁸O (sd, up is hotter)")
    ax.set_title("Each tested summer gets two gaps: back to the last one as hot, and on to the next")
    fig.savefig(FIG / "gap_example.png")
    plt.close(fig)
    print(f"explainer: {year} z {z:+.2f}, last as hot {before} ({mem} years), next {after} ({pla} years)")


def _real() -> dict[str, dict[str, tuple[float, float]]]:
    out: dict[str, dict[str, tuple[float, float]]] = {}
    key = ""
    for ln in (OUT / "referee_real.log").read_text().splitlines():
        if m := re.match(r"^(\w\w [\w ]+?): n \d+, diff ([-+][\d.]+), p ([\d.]+)", ln):
            key = m.group(1)
            out[key] = {"frozen": (float(m.group(2)), float(m.group(3)))}
        elif m := re.match(r"^\s+prewhitened size: n \d+, diff ([-+][\d.]+), p ([\d.]+)", ln):
            out[key]["prewhitened"] = (float(m.group(1)), float(m.group(2)))
    return out


def persistence() -> None:
    """Draw each region's difference before and after the benchmark's year-to-year persistence is removed."""
    real = _real()
    lag = dict(
        re.findall(r"^CZ (\w[\w ]+): size lag-1 r ([-+][\d.]+)", (OUT / "referee_persist.log").read_text(), re.M)
    )
    fig, ax = plt.subplots(figsize=(7.0, 3.6), layout="constrained")
    for i, (key, name) in enumerate(ROWS):
        y = len(ROWS) - 1 - i + (0.6 if i < 4 else 0.0)
        (a, pa), (b, pb) = real[key]["frozen"], real[key]["prewhitened"]
        ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.8})
        ax.plot(a, y, "D", color=ORANGE if pa < 0.05 else FAINT, ms=5)
        ax.plot(b, y, "o", color=BLUE, ms=5)
        ax.text(-0.62, y, name, ha="right", va="center", fontsize=7.5, color=INK)
        print(f"persistence: {key} frozen {a:+.3f} (p {pa:.3f}) -> prewhitened {b:+.3f} (p {pb:.3f})")
    ax.text(
        -0.62,
        7.35,
        f"Alpine tree rings (year-to-year r {lag['Alpine']})",
        ha="right",
        fontsize=7.5,
        color=INK,
        weight="bold",
    )
    ax.text(
        -0.62,
        2.75,
        f"Czech oak (year-to-year r {lag['Czech oak']})",
        ha="right",
        fontsize=7.5,
        color=INK,
        weight="bold",
    )
    ax.axvline(0, color=INK2, lw=0.7, ls=(0, (3, 3)))
    ax.text(0.16, 6.6 + 0.3, "as frozen (orange: passed)", ha="left", fontsize=7.5, color=ORANGE)
    ax.text(-0.05, 6.6 + 0.3, "carry-over removed", ha="right", fontsize=7.5, color=BLUE)
    ax.set_xlim(-0.62, 0.55)
    ax.set_ylim(-0.6, 7.7)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Memory minus placebo (index units per log year)")
    ax.set_title("Remove the tree rings' carry-over between summers, and the passes go")
    fig.savefig(FIG / "persistence_check.png")
    plt.close(fig)
    print(f"persistence: size lag-1 r {lag}")


def power() -> None:
    """Draw how often the test passes on memory-free and memory-injected synthetic indices on Czech oak."""
    text = (OUT / "referee_sim.log").read_text().split("CZ Czech oak:")[1]
    pts = [
        (0.0, float(r), float(s)) for r, s in re.findall(r"R2 0\.25, false-pass rate: ([\d.]+) \(SE ([\d.]+)\)", text)
    ]
    pts += [
        (float(e), float(r), float(s))
        for e, r, s in re.findall(r"R2 0\.25, power at ([\d.]+): ([\d.]+) \(SE ([\d.]+)\)", text)
    ]
    x, r, se = (np.array(c) for c in zip(*pts, strict=True))
    fig, ax = plt.subplots(figsize=(7.0, 3.4), layout="constrained")
    ax.errorbar(x, r * 100, yerr=2 * se * 100, color=BLUE, marker="o", ms=5, capsize=0, lw=1.2)
    ax.axhline(5, color=INK2, lw=0.7, ls=(0, (3, 3)))
    ax.text(0.44, 6.5, "5%: the pass line's false-alarm rate", fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.axvline(0.28, color=ORANGE, lw=0.7, ls=(0, (3, 3)))
    ax.text(0.285, 88, "the size the Alpine test\nsuggested", color=ORANGE, fontsize=7.5, va="top")
    for xi, ri in zip(x, r, strict=True):
        ax.text(float(xi) - 0.012, float(ri) * 100 + 4, f"{float(ri) * 100:.0f}%", fontsize=7.5, color=BLUE, ha="right")
    ax.set_xlim(-0.03, 0.45)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 0.15, 0.28, 0.40])
    ax.set_xlabel("Memory bias built into synthetic indices (index units per log year)")
    ax.set_ylabel("Runs that pass (%)")
    ax.set_title("On Czech oak, the test would catch a bias of the Alpine size less than half the time")
    fig.savefig(FIG / "power_czech_oak.png")
    plt.close(fig)
    for xi, ri, si in pts:
        print(f"power: injected {xi:.2f}, pass rate {ri:.3f} (SE {si:.3f})")


def main() -> None:
    """Draw every post figure into out/fig/."""
    figstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    for draw in (hero, idea, explainer, persistence, power):
        draw()
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()
