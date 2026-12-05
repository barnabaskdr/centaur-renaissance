"""Draw the paper's figure into out/fig/ from catalogue.py's out/catalogue.csv: (a) each culprit's own eclipse depth
against the KOI's catalogue depth, (b) culprit depth against odd-even difference, with the follow-up signals marked.
The post_* figures, for the Substack post, read the recheck logs. Run from this folder:
uv run python -m culprit_census.figures"""

import csv
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import ScalarFormatter
from probe_common import figstyle

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
YELLOW = figstyle.YELLOW
FAINT = figstyle.FAINT
ODD_EVEN_LINE = 6.7  # the confirmed planets' 99th percentile, from the paper's Section 4.2
NEIGHBOUR_LINE = 8.45  # the control neighbours' 99th percentile, from referee_rechecks.py summary
DEEP_PPM = 50_000


def culprits() -> None:
    """Plot each kept culprit's depth against its KOI's depth and write the culprit figure."""
    rows = list(csv.DictReader(open("out/catalogue.csv")))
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


BAND = re.compile(r"^  ([\d-]+) arcsec: tested (\d+)/(\d+) agree; new culprits (\d+)$", re.M)
LEAK = re.compile(r"at ([\d-]+) arcsec: median depth ratio ([\d.]+)")
CANDIDATE = re.compile(r"^  (K\d+\.\d+) \S+ P ([\d.]+) Rp ([\d.]+)", re.M)
FPP = re.compile(r"^(K\d+\.\d+) \S+ (likely planet|likely false positive|validated|unresolved)", re.M)
SIZES = ((1.0, "Earth"), (3.9, "Neptune"), (11.2, "Jupiter"))  # radii in Earth radii
PUBLISHED = ("K02139.01", "K02441.01")  # Bienias & Szabó's (2025) background candidates


def _groups(pattern: str, *, text: str) -> tuple[str, ...]:
    m = re.search(pattern, text)
    if m is None:
        raise SystemExit(f"no match for {pattern!r}")
    return m.groups()


def _save(fig: plt.Figure, *, name: str) -> None:
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


def _dip(x: np.ndarray, *, depth: float) -> np.ndarray:
    return 1 - depth * ((np.abs(x - 0.5) < 0.08) * 1.0)


def explainer() -> None:
    """Draw how a faint eclipsing pair beside a target star makes a planet-like dip in Kepler's pixels."""
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), constrained_layout=True, width_ratios=(1, 1, 1.25))
    target, pair = (0.42, 0.55), (0.66, 0.4)
    a, b, c = axs
    a.add_patch(Circle(target, 0.13, color=YELLOW, lw=0))
    a.add_patch(Circle(pair, 0.045, color=ORANGE, lw=0))
    a.add_patch(Circle((pair[0] + 0.07, pair[1]), 0.035, color=INK2, lw=0))
    a.annotate("target star", target, xytext=(0.42, 0.84), ha="center", fontsize=8, color=INK)
    a.annotate(
        "faint pair of stars\nthat eclipse\neach other", pair, xytext=(0.7, 0.06), ha="center", fontsize=8, color=ORANGE
    )
    a.set_title("1  On the sky: two separate sources", fontsize=8, color=INK)
    yy, xx = np.mgrid[0:6, 0:6] / 6 + 1 / 12
    light = sum(w * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 0.03) for (x, y), w in ((target, 1.0), (pair, 0.35)))
    for i in range(6):
        for j in range(6):
            b.add_patch(
                Rectangle(
                    (j / 6, i / 6),
                    1 / 6,
                    1 / 6,
                    color=BLUE,
                    alpha=0.08 + 0.8 * light[i, j] / light.max(),
                    lw=0.4,
                    ec="white",
                )
            )
    b.plot(*target, "+", color=INK, ms=9, mew=1.2, zorder=5)
    b.plot(*pair, "x", color=ORANGE, ms=6, mew=1.4, zorder=5)
    b.set_title("2  In Kepler's pixels: one blur", fontsize=8, color=INK)
    x = np.linspace(0, 1, 400)
    c.plot(x, 0.62 + 0.3 * _dip(x, depth=0.8), color=ORANGE, lw=1.4)
    c.text(0.0, 0.98, "the pair's own light: a deep eclipse", fontsize=8, color=ORANGE)
    c.plot(x, 0.12 + 0.3 * _dip(x, depth=0.12), color=BLUE, lw=1.4)
    c.text(
        0.0,
        0.47,
        "the blur, mostly the target's light:\na shallow dip that looks like a planet",
        fontsize=8,
        color=BLUE,
        va="bottom",
    )
    c.annotate("", xy=(1.0, 0.03), xytext=(0.0, 0.03), arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 0.8})
    c.text(0.5, 0.06, "time", fontsize=7.5, color=INK2, ha="center")
    c.set_title("3  Brightness over time", fontsize=8, color=INK)
    for ax in axs:
        ax.set(xlim=(0, 1), ylim=(0, 1.05))
        ax.set_box_aspect(1.05 if ax is not c else 0.84)
        ax.axis("off")
    _save(fig, name="post_explainer")


def separation() -> None:
    """Plot the new culprits per separation band, with how many KOIs there were checked against the table."""
    bands = BAND.findall(open("out/recheck_agree.log").read())
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    for i, (_, _, tested, new) in enumerate(bands):
        colour = ORANGE if tested == "0" else BLUE
        ax.bar(i, int(new), color=colour, width=0.65)
        note = "none checked\nagainst the table" if tested == "0" else f"{tested} checked\nagainst the table"
        ax.annotate(
            note, (i, int(new)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.5, color=colour
        )
    ax.set_xticks(range(len(bands)), [f"{b.replace('-', '–')}″" for b, *_ in bands])
    ax.set(xlabel="Distance of the culprit from the target star", ylabel="New culprits", ylim=(0, 105))
    _save(fig, name="post_separation")


def leak() -> None:
    """Plot how much of a real planet's transit shows up in its neighbours, by distance."""
    rows = LEAK.findall(open("out/recheck_trace.log").read())
    fig, ax = plt.subplots(figsize=(5.2, 3.0), constrained_layout=True)
    ax.bar(range(len(rows)), [float(r) for _, r in rows], color=BLUE, width=0.6)
    for i, (_, r) in enumerate(rows):
        ax.annotate(
            f"{float(r):.2f}",
            (i, float(r)),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color=INK,
        )
    ax.set_xticks(range(len(rows)), [f"{b.replace('-', '–')}″" for b, _ in rows])
    ax.set(
        xlabel="Neighbour's distance from a confirmed planet's star",
        ylim=(0, 1),
        ylabel="Transit depth in the neighbour\n(share of the star's own)",
    )
    _save(fig, name="post_leak")


def agreement() -> None:
    """Plot the comment-named culprits the census matched, split by whether a second neighbour also dimmed."""
    text = open("out/recheck_agree.log").read()
    same, named = map(int, _groups(r"named in a comment: (\d+), same star (\d+)", text=text)[::-1])
    wrong, rivals = map(int, _groups(r"comment-named with a rival at SNR 7: (\d+) wrong of (\d+)", text=text))
    rows = (
        ("a second neighbour\nalso dims", rivals - wrong, wrong),
        ("no second neighbour\ndims", same - (rivals - wrong), named - same - wrong),
    )
    fig, ax = plt.subplots(figsize=(6.0, 2.2), constrained_layout=True)
    for i, (_, ok, bad) in enumerate(rows):
        ax.barh(i, ok, color=BLUE, height=0.55)
        ax.barh(i, bad, left=ok, color=ORANGE, height=0.55)
        figstyle.label_at(ax, x=ok / 2, y=i, text=f"same star {ok}", colour="white", ha="center")
        if bad:
            figstyle.label_at(ax, x=ok + bad, y=i, text=f"another star {bad}", colour=ORANGE)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set(xlabel="KOIs whose certified comment names the culprit by number", xlim=(0, 30))
    _save(fig, name="post_agreement")


def followup() -> None:
    """Plot the planet-like culprit signals by period and implied size, marked by their exploratory FPP verdict."""
    rows = CANDIDATE.findall(open("out/catalogue_2026-11-30.txt").read())
    verdict = dict(FPP.findall(open("out/recheck_fpp.log").read()))
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    for radius, name in SIZES:
        ax.axhline(radius, color=FAINT, lw=0.7, ls=":")
        ax.annotate(name, (0.4, radius * 1.06), fontsize=7, color=INK2)
    groups = (
        ("likely false positive", INK2, "o", lambda v: v == "likely false positive"),
        ("not called a false positive", ORANGE, "D", lambda v: v != "likely false positive"),
    )
    for label, colour, marker, keep in groups:
        rs = [(float(p), float(r)) for k, p, r in rows if keep(verdict[k])]
        ax.plot([p for p, _ in rs], [r for _, r in rs], marker, color=colour, ms=5, lw=0)
        figstyle.label_at(
            ax, x=175, y=0.7 if colour == ORANGE else 0.6, text=f"{label} ({len(rs)})", colour=colour, ha="right"
        )
    published = [(float(p), float(r)) for k, p, r in rows if k in PUBLISHED]
    ax.plot([p for p, _ in published], [r for _, r in published], "o", mfc="none", mec=INK, ms=11, mew=0.8)
    figstyle.label_at(ax, x=published[0][0] * 1.3, y=published[0][1] * 0.9, text="published candidates", colour=INK)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(0.35, 180),
        ylim=(0.5, 16),
        xlabel="Period (days)",
        ylabel="Implied size (Earth radii)",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
    _save(fig, name="post_followup")


if __name__ == "__main__":
    figstyle.apply()
    culprits()
    explainer()
    separation()
    leak()
    agreement()
    followup()
