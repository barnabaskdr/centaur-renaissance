"""Draw the note's figure into out/fig/ from training_split.py's logged output (out/split.log): (a) share abroad by
degree band for each pre-doctoral training group with Wilson intervals, (b) records with an employer by band and group.
The post_* PNGs add a lay schematic, the raw-against-trained bands and the referee checks' shares (out/referee_*.log).
Arguments: none   (run with lab.py run hungary-phd-brain-drain doctorates_abroad.figures)"""

import os
import re

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from probe_common import figstyle

OUT = "out/fig"
INK, INK2 = "#191919", "#666666"
# Okabe–Ito dark blue, light grey and orange, distinct in lightness for greyscale print.
GROUPS = (
    ("HU", "trained in Hungary", "#0072B2", "o"),
    ("NONE", "none listed", "#BBBBBB", "s"),
    ("ABROAD", "trained abroad only", "#E69F00", "D"),
)
ROW = re.compile(r"^\s+(\d{4})–(\d{4})\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%–([\d.]+)%")
SHARE = re.compile(r"^(.+?): \d+ records, raw [\d.]+%, reweighted ([\d.]+)% \(([\d.]+)%–([\d.]+)%\)$", re.M)
FRESH = re.compile(
    r"^(updated [\d-]+|last updated before \d+): (\d+) records, raw ([\d.]+)% \(([\d.]+)%–([\d.]+)%\)$", re.M
)


def _bands() -> dict[str, list[tuple[str, int, float, float, float]]]:
    rows: dict[str, list[tuple[str, int, float, float, float]]] = {}
    group = ""
    for ln in open("out/split.log"):
        if m := re.match(r"^(\w+): \d+ with an employer", ln):
            group = m.group(1)
        elif m := ROW.match(ln):
            band = f"{m.group(1)}–{m.group(2)[2:]}"
            p, lo, hi = (float(m.group(i)) / 100 for i in (5, 6, 7))
            rows.setdefault(group, []).append((band, int(m.group(3)), p, lo, hi))
    return rows


def _intervals(ax, *, labels: list[str], shares: list[tuple[float, float, float]], colours: list[str]) -> None:
    for y, ((p, lo, hi), colour) in enumerate(zip(shares, colours, strict=True)):
        ax.plot([lo, hi], [y, y], color=colour, lw=1.4)
        ax.plot(p, y, "o", color=colour, ms=5)
        figstyle.label_at(ax, x=hi + 0.01, y=y, text=f"{p:.1%}", colour=colour)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(hi for _, _, hi in shares) + 0.08)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share working abroad (95% interval)")


def _save(fig, *, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


def post() -> None:
    """Draw the post's single-panel figures into out/fig/."""
    rows = _bands()
    fig, ax = plt.subplots(figsize=(5.0, 3.0), constrained_layout=True)
    for key, label, colour, dx in (
        ("ALL", "all records", "#D55E00", -0.08),
        ("HU", "trained in Hungary", "#0072B2", 0.08),
    ):
        x = [i + dx for i in range(len(rows[key]))]
        for xi, (_, _, _, lo, hi) in zip(x, rows[key], strict=True):
            ax.plot([xi, xi], [lo, hi], color=colour, lw=1.1)
        ax.plot(x, [r[2] for r in rows[key]], "o-", color=colour, ms=4, lw=1.2)
        figstyle.label_at(ax, x=x[-1] + 0.15, y=rows[key][-1][2], text=label, colour=colour)
    ax.set_xticks(range(len(rows["HU"])), labels=[r[0] for r in rows["HU"]])
    ax.set(xlim=(-0.4, 5.6), ylim=(0, 0.45), xlabel="Year of the Hungarian doctorate", ylabel="Share working abroad")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _save(fig, name="post_bands")
    conc = {
        k: (float(p) / 100, float(lo) / 100, float(hi) / 100)
        for k, p, lo, hi in SHARE.findall(open("out/referee_concurrent.log").read())
    }
    fig, ax = plt.subplots(figsize=(5.0, 2.0), constrained_layout=True)
    _intervals(
        ax,
        labels=["latest post abroad", "… and no current\nHungarian post", "… and not a postdoc\nor visiting post"],
        shares=[conc["frozen definition"], conc["no current Hungarian post"], conc["neither"]],
        colours=["#0072B2", INK2, INK2],
    )
    _save(fig, name="post_definitions")
    frame = {
        k: (float(p) / 100, float(lo) / 100, float(hi) / 100)
        for k, p, lo, hi in SHARE.findall(open("out/referee_frame.log").read())
    }
    fig, ax = plt.subplots(figsize=(5.0, 1.6), constrained_layout=True)
    _intervals(
        ax,
        labels=["found through the\nHungarian degree", "found through another\nentry, mostly a job"],
        shares=[frame["education entry carries a Hungarian registry id"], frame["only other entries do"]],
        colours=["#0072B2", "#E69F00"],
    )
    _save(fig, name="post_found")
    fresh = FRESH.findall(open("out/referee_fresh.log").read())
    fig, ax = plt.subplots(figsize=(5.0, 1.9), constrained_layout=True)
    _intervals(
        ax,
        labels=[f"{k.replace('last updated', 'updated').replace('-', '–')} ({n})" for k, n, *_ in fresh],
        shares=[(float(p) / 100, float(lo) / 100, float(hi) / 100) for _, _, p, lo, hi in fresh],
        colours=["#0072B2", INK2, "#E69F00"],
    )
    _save(fig, name="post_fresh")


def explainer() -> None:
    """Draw the lay schematic: which graduates the ORCID search can see, and how one record is read."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    ax.set(xlim=(0, 10), ylim=(0, 6.6), aspect="equal")
    ax.axis("off")
    ax.text(0, 6.55, "a  Who the search can see", fontsize=8, color=INK, va="top")
    ax.add_patch(Rectangle((0.2, 4.1), 3.6, 1.9, facecolor="#f2f2f2", edgecolor=INK2, lw=0.6))
    ax.text(0.35, 5.85, "Hungary's doctoral graduates,\n2000–2024", fontsize=7.5, color=INK, va="top")
    # Side scaled so the inner square's area is the post's 7% of the outer box.
    side = (0.07 * 3.6 * 1.9) ** 0.5
    ax.add_patch(Rectangle((3.8 - side - 0.12, 4.22), side, side, facecolor="#0072B2", edgecolor="none"))
    ax.annotate(
        "7%: in ORCID, the public registry of\nresearcher profiles, and found through\n"
        "any entry naming a Hungarian university",
        (3.68, 4.22 + side / 2),
        (4.5, 4.9),
        va="center",
        fontsize=7.5,
        color="#0072B2",
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 0.8},
    )
    ax.text(0, 3.55, "b  How one record is read", fontsize=8, color=INK, va="top")
    ax.add_patch(
        FancyBboxPatch(
            (0.2, 0.05),
            4.6,
            3.0,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor="#f7f7f7",
            edgecolor=INK2,
            lw=0.6,
        )
    )
    ax.text(0.45, 2.9, "A researcher's ORCID record", fontsize=7.5, weight="bold", color=INK, va="top")
    entries = (
        (
            "Education",
            "master's, Hungarian university",
            2.2,
            "studied in Hungary first\n(abroad first: a separate group)",
            "#0072B2",
        ),
        ("Education", "doctorate, Hungarian university", 1.55, "puts the record in the count", INK),
        ("Employment", "Hungarian institute (earlier)", 0.9, "", INK2),
        ("Employment", "university in Germany (latest)", 0.25, "latest employer abroad:\ncounted abroad", "#D55E00"),
    )
    for kind, what, y, note, colour in entries:
        ax.text(0.45, y + 0.12, kind, fontsize=6.5, color=INK2, va="bottom")
        ax.text(0.45, y + 0.08, what, fontsize=7.5, color=INK, va="top")
        if note:
            ax.annotate(
                note,
                (4.75, y),
                (5.4, y),
                va="center",
                fontsize=7.5,
                color=colour,
                arrowprops={"arrowstyle": "<-", "color": colour, "lw": 0.8},
            )
    _save(fig, name="post_explainer")


def split() -> None:
    """Draw the share abroad and records with an employer by band and training group from out/split.log."""
    rows = _bands()
    bands = [r[0] for r in rows["HU"]]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    for g, (key, label, colour, marker) in enumerate(GROUPS):
        x = [i + (g - 1) * 0.18 for i in range(len(bands))]
        for xi, (_, _, p, lo, hi) in zip(x, rows[key], strict=False):  # noqa: B007 - keeps the moved syntax tree
            axs[0].plot([xi, xi], [lo, hi], color=colour, lw=1.1)
        axs[0].plot(x, [r[2] for r in rows[key]], marker, color=colour, ms=4, lw=0, label=label)
    axs[0].set_xticks(range(len(bands)), labels=bands)
    axs[0].set(ylim=(0, 1), xlabel="Year of the Hungarian doctorate", ylabel="Share working abroad")
    axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    axs[0].set_title("a  Share abroad (95% intervals)", loc="left", fontsize=8, color=INK)
    bottom = [0] * len(bands)
    for key, label, colour, _ in GROUPS:
        n = [r[1] for r in rows[key]]
        axs[1].bar(range(len(bands)), n, bottom=bottom, color=colour, width=0.7, edgecolor="white", lw=1, label=label)
        bottom = [b + v for b, v in zip(bottom, n, strict=False)]
    axs[1].set_xticks(range(len(bands)), labels=bands)
    handles, labels = axs[1].get_legend_handles_labels()
    axs[1].legend(handles[::-1], labels[::-1], frameon=False, fontsize=7, loc="upper left")
    axs[1].set(xlabel="Year of the Hungarian doctorate", ylabel="Records with an employer")
    axs[1].set_title("b  Records by pre-doctoral training", loc="left", fontsize=8, color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_split.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    explainer()
    split()
    post()
