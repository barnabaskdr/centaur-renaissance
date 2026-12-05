"""Draw the note's figures into out/fig/: incident shares in each pair of groups the five frozen tests compared, with
Wilson 95% intervals, from the contested_seats_test.py, nationality_margin_test.py and town_seats_test.py logs; and
post_hoc_checks.py's gaps with bootstrap intervals. Run with lab.py run and the plots group."""

import csv
import math
import os
import re
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from probe_common import figstyle

from ballot_violence.analysis.post_hoc_checks import _units

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
TEST = re.compile(r"^\d\. (\w+) .*?: (\d+)/(\d+) vs (\d+)/(\d+), difference [+-][\d.]+, p ([\d.]+)")
# (log, test name, label, first group, second group); the margin test is taken from r13, the last one run
TESTS = (
    ("r10", "control", "Contest (259 units)", "contested", "unopposed"),
    ("r10", "main", "Winner", "government", "opposition"),
    ("r12", "nationality", "Majority tongue", "non-Magyar", "Magyar"),
    ("r13", "town", "Seat", "town", "rural"),
    ("r13", "margin", "Margin", "≤10 pts", "wider"),
)


def _wilson(k: int, *, n: int) -> tuple[float, float]:
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def tests() -> None:
    """Draw incident shares with Wilson intervals for each frozen test's pair of groups."""
    found = {}
    for log in {t[0] for t in TESTS}:
        for ln in open(f"out/{log}.log"):
            if m := TEST.match(ln):
                found[(log, m.group(1))] = m.groups()[1:]
    fig, axs = plt.subplots(1, len(TESTS), figsize=(6.7, 2.8), sharey=True, constrained_layout=True)
    for ax, (log, name, label, a, b) in zip(axs, TESTS, strict=True):
        ka, na, kb, nb, p = found[(log, name)]
        for x, k, n, colour in ((0, int(ka), int(na), "#555555"), (1, int(kb), int(nb), "#aaaaaa")):
            lo, hi = _wilson(k=k, n=n)
            ax.bar(x, k / n, width=0.7, color=colour, lw=0)
            ax.plot([x, x], [lo, hi], color=INK, lw=0.8)
            ax.annotate(
                f"{k}/{n}", (x, hi), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=INK
            )
        shown = "p < 0.0002" if float(p) < 0.0001 else f"p = {float(p):.2f}"
        ax.set_title(f"{label}\n{shown}", fontsize=8, color=INK)
        ax.set_xticks([0, 1], labels=[a, b], fontsize=8, rotation=30, ha="right")
        ax.set_xlim(-0.6, 1.6)
    axs[0].set_ylim(0, 0.75)
    axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axs[0].set_ylabel("District-elections with\na reported incident")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_tests.{ext}")
    plt.close(fig)


GAP = re.compile(r"^  (all units, incident|stated only|acts): gap ([+-][\d.]+),")
NEWCOMBE = re.compile(r"^  (all units, incident|stated only|acts): Newcombe 95% CI ([+-][\d.]+) to ([+-][\d.]+)")
OUTCOMES = (
    ("all units, incident", "any incident", BLUE),
    ("stated only", "districts with a statement only", INK2),
    ("acts", "concrete acts in 1905 only", ORANGE),
)


def gaps() -> None:
    """Draw the post-hoc checks' gaps with their bootstrap intervals."""
    rows: dict[str, dict[str, tuple[float, float, float]]] = {}
    name, ci = "", (0.0, 0.0)
    for ln in open("out/robust.log"):
        if re.match(r"^\d[a-z]?\. ", ln):
            name = ln.split(". ", 1)[1].strip()
        elif m := NEWCOMBE.match(ln):
            ci = (float(m.group(2)), float(m.group(3)))
        elif m := GAP.match(ln):
            rows.setdefault(name, {})[m.group(1)] = (float(m.group(2)), *ci)
    labels = {
        "contested vs unopposed": "Contested vs unopposed",
        "government-won": "Government-won vs opposition",
        "non-Magyar majority": "Non-Magyar vs Magyar majority",
        "town seat": "Town vs rural seat",
        "margin <=10%": "Margin ≤10 points vs wider",
    }
    fig, ax = plt.subplots(figsize=(6.7, 3.2), constrained_layout=True)
    ax.axvspan(-0.15, 0.15, color="#eeeeee", lw=0)
    ax.axvline(0, color=INK2, lw=0.6)
    for i, key in enumerate(labels):
        for j, (outcome, label, colour) in enumerate(OUTCOMES):
            d, lo, hi = rows[key][outcome]
            y = -i + (1 - j) * 0.22
            ax.plot([lo, hi], [y, y], color=colour, lw=1.2)
            ax.plot(d, y, "o", color=colour, ms=3.5, label=label if i == 0 else None)
    ax.set_yticks([-i for i in range(len(labels))], labels=list(labels.values()))
    ax.set_xticks([t / 100 for t in range(-30, 46, 15)])
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v * 100:+.0f}".replace("-", "−"))
    )
    ax.set_xlabel(
        "Gap in reported-incident share, first group minus second, percentage points\n"
        "(shaded: the ±15-point line set before the tests)"
    )
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig2_gaps.{ext}")
    plt.close(fig)


STATES = (("incident", ORANGE), ("calm", BLUE), ("none", "#cccccc"))


def _counts() -> Counter:
    return Counter((u["county"], u["year"], u["state"]) for u in _units())


def post_coverage() -> None:
    """Draw each county's incident, calm and no-statement district-elections in 1896 and 1905."""
    c = _counts()
    counties = sorted({k[0] for k in c}, key=lambda k: -sum(v for (cn, _, _), v in c.items() if cn == k))
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 4.6), sharey=True, constrained_layout=True)
    for ax, year in zip(axs, (1896, 1905), strict=True):
        for i, county in enumerate(counties):
            left = 0
            for state, colour in STATES:
                n = c[(county, year, state)]
                ax.barh(-i, n, left=left, color=colour, height=0.75, lw=0)
                left += n
        total = {s: sum(c[(cn, year, s)] for cn in counties) for s, _ in STATES}
        ax.set_title(
            f"{year}: {total['incident']} incident, {total['calm']} calm, {total['none']} no statement",
            fontsize=8,
            color=INK,
        )
        ax.set_xlabel("District-elections")
    axs[0].set_yticks([-i for i in range(len(counties))], labels=counties, fontsize=7)
    for state, colour in STATES:
        axs[1].plot([], [], "s", color=colour, label="no statement" if state == "none" else state)
    axs[1].legend(fontsize=7, frameon=False, loc="lower right")
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/post_coverage.png")
    plt.close(fig)


def _paired() -> list[tuple[str, str, str]]:
    liberal, skip, second = {}, set(), {}
    for r in csv.DictReader(open("out/r3_two_papers.tsv"), delimiter="\t"):
        if r["code"] == "none":
            skip.add(r["district"])
        elif r["party"] == "Liberal" and r["code"] != "note":
            liberal[r["district"]] = (
                "incident"
                if r["code"] in ("concrete", "charge", "concrete+charge")
                else "calm"
                if r["code"].startswith("calm")
                else "result only"
            )
    for r in csv.DictReader(open("out/county_1896.tsv"), delimiter="\t"):
        if r["district"] in liberal and r["class"] == "incident":
            second[r["district"]] = "incident"
    return [(d, second.get(d, "no statement"), code) for d, code in liberal.items() if d not in skip]


def post_pairs() -> None:
    """Draw the 1896 districts covered by both a Liberal paper and a second paper, each paper's code side by side."""
    rows = _paired()
    colour = {"incident": ORANGE, "calm": BLUE, "result only": "#cccccc", "no statement": "#cccccc"}
    fig, ax = plt.subplots(figsize=(4.6, 4.4), constrained_layout=True)
    for i, (_, second, liberal) in enumerate(rows):
        for x, code in ((0, second), (1, liberal)):
            ax.add_patch(plt.Rectangle((x - 0.47, -i - 0.42), 0.94, 0.84, color=colour[code], lw=0))
            ax.text(x, -i, code, ha="center", va="center", fontsize=7, color=INK)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-len(rows) + 0.5, 0.5)
    ax.set_yticks([-i for i in range(len(rows))], labels=[r[0] for r in rows], fontsize=7)
    ax.set_xticks([0, 1], labels=["Second paper", "Liberal paper"], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(f"{OUT}/post_pairs.png")
    plt.close(fig)


def post_elections() -> None:
    """Draw incident, calm and no-statement shares of contested and unopposed polls in each election."""
    units = _units()
    groups = [(y, k) for y in (1896, 1905) for k in ("contested", "unopposed")]
    code = {"contested": "yes", "unopposed": "no"}
    sets = {g: [u for u in units if u["year"] == g[0] and u["contested"] == code[g[1]]] for g in groups}
    fig, ax = plt.subplots(figsize=(6.7, 2.4), constrained_layout=True)
    for i, (year, kind) in enumerate(groups):
        us = sets[(year, kind)]
        left = 0.0
        for state, colour in STATES:
            share = sum(u["state"] == state for u in us) / len(us)
            ax.barh(-i, share, left=left, color=colour, height=0.7, lw=0)
            if share > 0.06:
                ax.text(left + share / 2, -i, f"{share:.0%}", ha="center", va="center", fontsize=7, color=INK)
            left += share
        if year == 1905 and kind == "contested":
            acts = sum(u["act"] for u in us)
            ax.annotate(
                f"concrete acts: {acts}",
                (1, -i),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=7,
                va="center",
                color=INK2,
            )
    ax.set_yticks(
        [-i for i in range(len(groups))], labels=[f"{y} {k} ({len(sets[(y, k)])})" for y, k in groups], fontsize=8
    )
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of district-elections: incident (orange), calm (blue), no statement (grey)")
    fig.savefig(f"{OUT}/post_elections.png")
    plt.close(fig)


def _person(ax: Axes, *, x: float, y: float, colour: str, size: float = 1.0) -> None:
    ax.add_patch(Circle((x, y + 0.55 * size), 0.18 * size, color=colour, lw=0))
    ax.add_patch(
        FancyBboxPatch(
            (x - 0.2 * size, y), 0.4 * size, 0.36 * size, boxstyle="round,pad=0,rounding_size=0.12", color=colour, lw=0
        )
    )


def _poll(ax: Axes) -> None:
    ax.add_patch(Rectangle((2.6, 3.3), 4.4, 0.5, color=INK2, lw=0))
    for x in (3.4, 4.8, 6.2):
        _person(ax, x=x, y=3.85, colour=INK2)
    ax.text(4.8, 5.0, "The committee", ha="center", fontsize=8, color=INK)
    _person(ax, x=4.8, y=2.0, colour=BLUE)
    ax.text(5.15, 2.85, "\u201cI vote for \u2026!\u201d", fontsize=8, color=BLUE)
    for i in range(7):
        _person(ax, x=1.6 + i * 0.6, y=0.3, colour="#bbbbbb", size=0.8)
    ax.text(3.4, -0.35, "Waiting voters hear every vote", ha="center", va="top", fontsize=8, color=INK2)
    for x in (0.7, 8.9):
        for k in range(5):
            ax.plot(x, 1.0 + k * 0.8, "^", color=INK, ms=5)
    ax.text(8.9, 0.6, "Gendarmes\nor soldiers", ha="center", va="top", fontsize=8, color=INK)
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.2, 6.4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("1  An open-ballot poll", fontsize=8, color=INK)


def _paper(ax: Axes, *, x: float, y: float, name: str) -> None:
    ax.add_patch(Rectangle((x - 0.8, y - 0.6), 1.6, 1.2, fc="white", ec=INK2, lw=0.8))
    ax.add_patch(Rectangle((x - 0.65, y + 0.25), 1.3, 0.2, color=INK2, lw=0))
    for k in range(3):
        ax.plot([x - 0.65, x + 0.65], [y + 0.02 - k * 0.22] * 2, color="#bbbbbb", lw=1.2)
    ax.text(x, y - 0.75, name, ha="center", va="top", fontsize=8, color=INK)


def _codes(ax: Axes) -> None:
    targets = (("incident", ORANGE, 5.0), ("calm", BLUE, 3.0), ("nothing on how\nthe poll went", "#cccccc", 1.0))
    for text, colour, y in targets:
        ax.add_patch(
            FancyBboxPatch(
                (6.2, y - 0.45), 3.6, 0.9, boxstyle="round,pad=0,rounding_size=0.2", fc=colour, alpha=0.35, lw=0
            )
        )
        ax.text(8.0, y, text, ha="center", va="center", fontsize=8, color=INK)
    _paper(ax, x=1.4, y=5.0, name="National daily")
    _paper(ax, x=1.4, y=1.6, name="County paper")
    ax.add_patch(FancyArrowPatch((2.3, 5.0), (6.1, 5.0), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=0.9))
    ax.text(4.2, 5.25, "mostly reports trouble", ha="center", va="bottom", fontsize=7.5, color=INK2)
    for _, _, y in targets:
        ax.add_patch(FancyArrowPatch((2.3, 1.8), (6.1, y), arrowstyle="-|>", mutation_scale=9, color=INK, lw=0.9))
    ax.text(4.2, 0.15, "a column on every poll", ha="center", va="top", fontsize=7.5, color=INK)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, 6.4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("2  What a paper can say about one poll", fontsize=8, color=INK)


def post_explainer() -> None:
    """Draw the lay explainer: an open-ballot poll, and the three things a paper can report about it."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 3.0), constrained_layout=True)
    _poll(a)
    _codes(b)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/post_explainer.png")
    plt.close(fig)


def post() -> None:
    """Draw the Substack post's extra figures."""
    post_explainer()
    post_coverage()
    post_pairs()
    post_elections()


if __name__ == "__main__":
    figstyle.apply()
    tests()
    gaps()
    post()
