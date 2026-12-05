"""Draw the paper's figure and the post's five into out/fig/: next-child slope per census beside its district shuffle
(district_cluster_checks, sibship_clustering), a lay schematic of the question, boy share after all-boy and all-girl
siblings, ICC against the neighbour placebo, slope at age caps 17 and 12, and dispersion by family size (children <=12).
Needs the plots group; run with lab.py run baby-sex-coin-flip sibling_sex.figures."""

import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from probe_common import figstyle

OUT = "out/fig"
STORE = "out"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
# IPUMS extract number per census, and its transcriber (LDS volunteers or Ancestry.com)
CENSUSES = (
    ("1850", "00011", "LDS"),
    ("1860", "00012", "Ancestry"),
    ("1870", "00013", "Ancestry"),
    ("1880", "00003", "LDS"),
    ("1900", "00005", "Ancestry"),
    ("1910", "00004", "Ancestry"),
    ("1920", "00009", "Ancestry"),
    ("1930", "00007", "Ancestry"),
    ("1940", "00008", "Ancestry"),
)
SERIES = (
    ("", -0.16, BLUE, "o", "Observed"),
    ("_shuffled", 0.16, ORANGE, "D", "Sexes shuffled in district (county pre-1880)"),
)


def slopes() -> None:
    """Draw the observed and district-shuffled next-child slopes per census."""
    fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
    for i, (_year, n, keyer) in enumerate(CENSUSES):
        for suffix, dx, colour, marker, name in SERIES:
            d = json.load(open(f"{STORE}/sibs_usa_{n}_max12{suffix}.json"))
            lo, hi = d["ci95"]["beta"]
            if not suffix:
                _, lo, hi = json.load(open(f"{STORE}/referee_usa_{n}.json"))["cluster_ci95"]["beta"]
            face = colour if keyer == "Ancestry" else "white"
            ax.plot([i + dx, i + dx], [lo, hi], color=colour, lw=1.2)
            ax.plot(
                i + dx,
                d["point"]["beta"],
                marker,
                color=colour,
                mfc=face,
                mew=1.2,
                ms=4.5,
                label=name if i == 1 else None,
            )
    ax.axhline(0, color=INK2, lw=0.5)
    ax.axvline(3.5, color=INK2, lw=0.5, ls=":")
    ax.text(3.5, ax.get_ylim()[1], "no 1890", ha="center", va="top", fontsize=7.5, color=INK, backgroundcolor="white")
    ax.set_xticks(range(len(CENSUSES)), labels=[f"{y}\n{k}" for y, _, k in CENSUSES])
    ax.set_ylabel("Change in P(next child is a boy)\nper unit of older siblings' boy share")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.text(
        0.99,
        0.02,
        "Hollow markers: transcribed by LDS volunteers",
        transform=ax.transAxes,
        ha="right",
        fontsize=7.5,
        color=INK,
    )
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_slopes.{ext}")
    plt.close(fig)


def _save(fig: plt.Figure, *, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


def _point(n: str, *, suffix: str = "_max12") -> dict:
    return json.load(open(f"{STORE}/sibs_usa_{n}{suffix}.json"))


# Draw one child as a coloured disc lettered B or G.
def _child(ax: plt.Axes, *, x: float, y: float, sex: str) -> None:
    colour = {"B": figstyle.BLUE, "G": figstyle.ORANGE, "?": "white"}[sex]
    ax.add_patch(Circle((x, y), 0.22, facecolor=colour, edgecolor=figstyle.INK2 if sex == "?" else colour, lw=0.8))
    ax.text(
        x, y, sex, ha="center", va="center", fontsize=7, color=figstyle.INK if sex == "?" else "white", weight="bold"
    )


def _row(ax: plt.Axes, *, sexes: str, x: float, y: float) -> None:
    for i, sex in enumerate(sexes):
        _child(ax, x=x + i * 0.55, y=y, sex=sex)


def explainer() -> None:
    """Draw the lay schematic: the question, the two ideas it tells apart, and where the records can mislead."""
    spans = ((0.5, 2.1), (0.0, 3.0), (0.2, 2.8))
    fig, axs = plt.subplots(
        3, 1, figsize=(5.2, 5.0), height_ratios=[hi - lo for lo, hi in spans], constrained_layout=True
    )
    for ax, ylim in zip(axs, spans, strict=True):
        ax.set(xlim=(0, 10), ylim=ylim, aspect="equal")
        ax.axis("off")
    ax = axs[0]
    ax.set_title("a  The question", fontsize=8, color=figstyle.INK)
    _row(ax, sexes="BBG", x=0.6, y=1.5)
    ax.annotate("", (3.25, 1.5), (2.05, 1.5), arrowprops={"arrowstyle": "->", "color": figstyle.INK2, "lw": 1})
    _child(ax, x=3.6, y=1.5, sex="?")
    ax.text(1.15, 0.85, "older siblings", ha="center", va="top", fontsize=7.5, color=figstyle.INK2)
    ax.text(3.6, 0.85, "next child", ha="center", va="top", fontsize=7.5, color=figstyle.INK2)
    ax.text(
        4.4,
        1.5,
        "If the older children are mostly boys,\nis the next one likelier to be a boy too?",
        va="center",
        fontsize=8,
        color=figstyle.INK,
    )
    ax = axs[1]
    ax.set_title("b  Two ideas to tell apart", fontsize=8, color=figstyle.INK)
    for x0, head, rows, foot in (
        (0.3, "Fair coin", ("BGGB", "GBBG", "BGBB"), "Every family has even odds.\nOlder siblings tell you nothing."),
        (
            5.4,
            "Weighted coins",
            ("BBBG", "GGGG", "BBBB"),
            "Some families lean to boys,\nsome to girls. Boys follow boys.",
        ),
    ):
        ax.text(x0, 2.95, head, fontsize=8, weight="bold", color=figstyle.INK, va="top")
        for j, sexes in enumerate(rows):
            _row(ax, sexes=sexes, x=x0 + 0.3, y=2.25 - j * 0.6)
        ax.text(x0, 0.68, foot, fontsize=7.5, color=figstyle.INK2, va="top")
    ax.plot([5.0, 5.0], [0.1, 2.9], color=figstyle.FAINT, lw=0.6)
    ax = axs[2]
    ax.set_title("c  How a family reached my count, and where it can go wrong", fontsize=8, color=figstyle.INK)
    steps = (
        ("family\nat home", "children who died\nor left are missing"),
        ("enumerator\nwrites by hand", "a sex repeated\ndown the page"),
        ("typed a\ncentury later", "misread or\nrepeated entries"),
        ("IPUMS fills\ngaps", "a missing sex\ncopied nearby"),
    )
    for i, (box, risk) in enumerate(steps):
        x = 1.25 + i * 2.5
        ax.add_patch(
            FancyBboxPatch(
                (x - 1.0, 1.75),
                2.0,
                0.95,
                boxstyle="round,pad=0.02,rounding_size=0.15",
                facecolor="#f2f2f2",
                edgecolor=figstyle.INK2,
                lw=0.6,
            )
        )
        ax.text(x, 2.22, box, ha="center", va="center", fontsize=7.5, color=figstyle.INK)
        ax.annotate("", (x, 1.15), (x, 1.7), arrowprops={"arrowstyle": "->", "color": figstyle.ORANGE, "lw": 0.9})
        ax.text(x, 1.05, risk, ha="center", va="top", fontsize=7, color=figstyle.ORANGE)
        if i < len(steps) - 1:
            ax.annotate(
                "", (x + 1.45, 2.22), (x + 1.05, 2.22), arrowprops={"arrowstyle": "->", "color": figstyle.INK2, "lw": 1}
            )
    _save(fig, name="post_explainer")


def after_boys_girls() -> None:
    """Draw the share of later children who are boys after all-boy and after all-girl older siblings."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0), constrained_layout=True)
    for i, (_year, n, _k) in enumerate(CENSUSES):
        d = _point(n)
        boys, girls = 100 * d["point"]["boy_after_all_boys"], 100 * d["point"]["boy_after_all_girls"]
        ax.plot([i, i], [girls, boys], color=figstyle.FAINT, lw=1.5, zorder=1)
        ax.plot(i, boys, "o", color=figstyle.BLUE, ms=5)
        ax.plot(i, girls, "o", color=figstyle.ORANGE, ms=5)
    figstyle.label_at(
        ax,
        x=len(CENSUSES) - 1,
        y=100 * _point("00008")["point"]["boy_after_all_boys"],
        text="after all boys",
        colour=figstyle.BLUE,
    )
    figstyle.label_at(
        ax,
        x=len(CENSUSES) - 1,
        y=100 * _point("00008")["point"]["boy_after_all_girls"],
        text="after all girls",
        colour=figstyle.ORANGE,
    )
    ax.set_xticks(range(len(CENSUSES)), labels=[y for y, _, _ in CENSUSES])
    ax.set_xlim(-0.5, len(CENSUSES) + 0.6)
    ax.set_ylabel("Next child is a boy (%)")
    _save(fig, name="post_after_boys_girls")


def icc_placebo() -> None:
    """Draw the within-family ICC beside the neighbour placebo per census."""
    fig, ax = plt.subplots(figsize=(6.4, 2.8), constrained_layout=True)
    for i, (_year, n, _k) in enumerate(CENSUSES):
        r = json.load(open(f"{STORE}/referee_usa_{n}.json"))
        icc, lo, hi = r["cluster_ci95"]["rho"]
        ax.plot([i - 0.12] * 2, [lo, hi], color=figstyle.BLUE, lw=1.2)
        ax.plot(i - 0.12, icc, "o", color=figstyle.BLUE, ms=4.5)
        pl = r["placebo_real"]
        ax.plot([i + 0.12] * 2, pl["ci95"], color=figstyle.ORANGE, lw=1.2)
        ax.plot(i + 0.12, pl["r"], "D", color=figstyle.ORANGE, ms=4)
    ax.axhline(0, color=figstyle.INK2, lw=0.5)
    figstyle.label_at(ax, x=4 - 0.12, y=0.0052, text="siblings", colour=figstyle.BLUE, ha="right")
    figstyle.label_at(ax, x=8 + 0.12, y=0.0008, text="neighbouring\nfamilies", colour=figstyle.ORANGE)
    ax.set_xticks(range(len(CENSUSES)), labels=[y for y, _, _ in CENSUSES])
    ax.set_xlim(-0.5, len(CENSUSES) + 0.5)
    ax.set_ylabel("Correlation of sexes")
    _save(fig, name="post_icc_placebo")


def age_cap() -> None:
    """Draw each census's slope with children up to 17 against up to 12."""
    fig, ax = plt.subplots(figsize=(5.2, 2.8), constrained_layout=True)
    run = [(y, n) for y, n, _ in CENSUSES if os.path.exists(f"{STORE}/sibs_usa_{n}_max17.json")]
    for i, (_y, n) in enumerate(run):
        b17, b12 = _point(n, suffix="_max17")["point"]["beta"], _point(n)["point"]["beta"]
        ax.annotate("", (i, b12), (i, b17), arrowprops={"arrowstyle": "->", "color": figstyle.INK2, "lw": 0.8})
        ax.plot(i, b17, "o", color=figstyle.ORANGE, ms=4.5)
        ax.plot(i, b12, "o", color=figstyle.BLUE, ms=4.5)
    figstyle.label_at(
        ax, x=0, y=_point(run[0][1], suffix="_max17")["point"]["beta"], text="children up to 17", colour=figstyle.ORANGE
    )
    figstyle.label_at(ax, x=0, y=_point(run[0][1])["point"]["beta"], text="up to 12", colour=figstyle.BLUE)
    ax.axhline(0, color=figstyle.INK2, lw=0.5)
    ax.set_xticks(range(len(run)), labels=[y for y, _ in run])
    ax.set_ylabel("Next-child slope")
    _save(fig, name="post_age_cap")


def dispersion() -> None:
    """Draw the variance of boys per family over the binomial's, by number of children, for 1900-1940."""
    fig, ax = plt.subplots(figsize=(5.2, 2.8), constrained_layout=True)
    for _, n, _k in CENSUSES[4:]:
        by = _point(n)["dispersion_by_size"]
        sizes = sorted(int(k) for k in by)
        ax.plot(sizes, [by[str(k)]["dispersion"] for k in sizes], "-o", ms=3, lw=1, color=figstyle.BLUE, alpha=0.6)
    ax.axhline(1, color=figstyle.INK2, lw=0.5, ls=":")
    ax.set_xlim(1.7, 9.0)
    figstyle.label_at(ax, x=8.2, y=1.0, text="coin flip", colour=figstyle.INK2)
    ax.set_title("One line per census, 1900-1940")
    ax.set_xlabel("Children 12 or under in the family")
    ax.set_ylabel("Variance of boys ÷ coin-flip variance")
    _save(fig, name="post_dispersion")


if __name__ == "__main__":
    figstyle.apply()
    explainer()
    slopes()
    after_boys_girls()
    icc_placebo()
    age_cap()
    dispersion()
