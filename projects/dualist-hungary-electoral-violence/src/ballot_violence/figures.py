"""Draw the note's figures into out/fig/: incident shares in each pair of groups the five frozen tests compared, with
Wilson 95% intervals, from the contested_seats_test.py, nationality_margin_test.py and town_seats_test.py logs; and
post_hoc_checks.py's gaps with bootstrap intervals. Run with lab.py run and the plots group."""

import math
import os
import re

import matplotlib.pyplot as plt
from probe_common import figstyle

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
        with open(f"out/{log}.log") as fh:
            for ln in fh:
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
    with open("out/robust.log") as fh:
        for ln in fh:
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


if __name__ == "__main__":
    figstyle.apply()
    tests()
    gaps()
