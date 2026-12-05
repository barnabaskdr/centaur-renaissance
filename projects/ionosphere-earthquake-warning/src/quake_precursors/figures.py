"""Draw the paper's three figures from logged outputs into out/fig/: how often each rule fires before quakes against
random windows, USUD's daily depletion, and the Noto depletion against distance and latitude. Rates come from the
held-out CSVs, depletion from noto_station_rule.py.
Arguments: none   (from the probe folder, with the plots group)"""

import csv
import datetime as dt
import math
import os
import re

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from probe_common import figstyle

from quake_precursors.station.noto_station_rule import CLAIMED, NOTO, PNA_MIN, _days

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
RULES = [
    "R1+q",
    "R1",
    "R2",
    "R2+q",
    "R3",
    "R3+q",
    "R4",
    "R4+q",
    "R5",
    "R5+q",
    "S2",
    "S2+q",
    "S3",
    "S3+q",
    "S4",
    "S4+q",
    "S5",
    "S5+q",
]
STRATA = (
    ("e_hourly_b_rules", "Hourly maps, 2014–2022 (108 quakes)"),
    ("e_held_b_rules", "2-hourly maps, 1998–2014 (256)"),
)
CROWDED = {"CHOF", "TSKB", "ISHI", "TSK2"}  # within 120 km of USUD; listed in Table 3
SHOWN = (dt.date(2023, 9, 1), dt.date(2024, 1, 10))
STATION = re.compile(r"controls (\d+) of 20")
LATER = (  # Table 4's rows: label, log, the rule's summary-line prefix
    ("Li, any hour", "n_mexico", "MX:"),
    ("Li, 6+ hours", "n_mexico", "MX6:"),
    ("Rasheed, agreement", "o_dtsf_2h", "DTS3:"),
    ("Rasheed, F ≥ 0.70", "p_dtsf_freq", "DTSF 0.70:"),
    ("Feng, conjugate", "q_hualien", "HC:"),
    ("Feng, 20 TECU+", "q_hualien", "HC20:"),
)
LATER_RATE = re.compile(r"(?: hourly)? (\d+)/(\d+) vs ([\d.]+)")


def _style() -> None:
    figstyle.apply()
    plt.rcParams["savefig.dpi"] = 330


def _save(fig, *, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)


def _wilson(k: int, *, n: int) -> tuple[float, float]:
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def rates() -> None:
    """Plot each stratum's event against control firing rates per rule."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True, constrained_layout=True)
    for ax, (stem, title) in zip(axs, STRATA, strict=False):
        rows = list(csv.DictReader(open(f"out/{stem}.csv")))
        n = len(rows)
        ax.fill_between([0, 1], [0, 1], [1.02, 1.02], color=BLUE, alpha=0.06, lw=0)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8)
        ax.text(0.03, 0.97, "fires more often before quakes", fontsize=7, color=INK2, va="top")
        spots: dict[tuple[float, float], int] = {}
        for rule in RULES:
            k = sum(int(r[rule]) for r in rows)
            ctrl = sum(float(r[f"ctrl_{rule}"]) for r in rows) / n
            lo, hi = _wilson(k=k, n=n)
            primary = rule == "R1+q"
            colour = ORANGE if primary else BLUE
            ax.plot([ctrl, ctrl], [lo, hi], color=colour, lw=0.8, alpha=0.6)
            ax.plot(ctrl, k / n, "o", color=colour, ms=5 if primary else 3.5, mec="white", mew=0.5, clip_on=False)
            if primary:
                ax.annotate(
                    "R1+q (primary)", (ctrl, k / n), xytext=(5, -10), textcoords="offset points", fontsize=7, color=INK
                )
            elif rule == "R1":
                ax.annotate(
                    "R1",
                    (ctrl, k / n),
                    xytext=(-22, 12),
                    textcoords="offset points",
                    fontsize=7,
                    color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.5},
                )
            else:
                spot = (round(ctrl * 40) / 40, round(k / n * 40) / 40)
                spots[spot] = spots.get(spot, 0) + 1
        for (x, y), count in spots.items():
            if count > 1:
                ax.annotate(
                    f"×{count}", (x, y), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=7, color=INK
                )
        ax.text(
            0.98,
            0.04,
            "R2–R5 and S2–S5, with and\nwithout +q: the upper-right\ncluster",
            fontsize=7,
            color=INK2,
            ha="right",
            va="bottom",
        )
        ax.set_title(title, loc="left", fontsize=8, color=INK)
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), aspect="equal", xlabel="Share of random windows with a firing")
    axs[0].set_ylabel("Share of held-out quakes\npreceded by a firing")
    _save(fig, name="fig1_rates")


def _x(d: dt.date) -> float:
    return float(mdates.date2num(d))


def usud() -> None:
    """Plot the USUD station's vertical TEC with its scored days."""
    d = np.load("out/i_usud_vtec.npz")
    days = [dt.date.fromisoformat(s) for s in d["days"]]
    scored = _days(days=days, v=d["vtec"], quiet=dict.fromkeys(days, True), centred=False)
    fig, ax = plt.subplots(figsize=(7.0, 2.6), constrained_layout=True)
    span = [SHOWN[0] + dt.timedelta(days=i) for i in range((SHOWN[1] - SHOWN[0]).days + 1)]
    ys = [scored[k][0] if k in scored else np.nan for k in span]  # a missing day breaks the line
    ax.plot([_x(k) for k in span], ys, color=BLUE, lw=1.2, marker="o", ms=2)
    ax.axhline(PNA_MIN, color=INK2, lw=0.8, ls="--")
    ax.axvspan(_x(NOTO - dt.timedelta(days=30)), _x(NOTO), color=INK2, alpha=0.08, lw=0)
    ax.axvline(_x(NOTO), color=INK, lw=0.8)
    for c in CLAIMED:
        ax.plot(_x(c), scored[c][0], "o", color=ORANGE, ms=5)
    ax.annotate(
        "claimed\nprecursor days",
        (_x(CLAIMED[1]), scored[CLAIMED[1]][0]),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=7,
        color=INK,
    )
    ax.annotate(
        "Noto, 1 Jan 2024",
        (_x(NOTO), ax.get_ylim()[1]),
        xytext=(-4, -10),
        textcoords="offset points",
        ha="right",
        fontsize=7,
        color=INK,
    )
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("1 %b %Y"))
    ax.set_xlim(_x(SHOWN[0]) - 2, _x(SHOWN[1]))
    ax.set_ylabel("Daily peak depletion\nbelow the limit (TECU)")
    _save(fig, name="fig2_usud")


def spatial() -> None:
    """Plot the spatial test's station P against distance from the epicentre."""
    pat = re.compile(r"^([A-Z0-9]{4})\s+(\d+)\s+([\d.]+)\s+True")
    rows = [m.groups() for ln in open("out/k_spatial.log") if (m := pat.match(ln))]
    km = [float(r[1]) for r in rows]
    pna = [float(r[2]) for r in rows]
    lat = [float(np.load(f"out/spatial/{r[0].lower()}.npz")["pos"][0]) for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True, constrained_layout=True)
    for ax, xv, label, letter in (
        (axs[0], km, "Distance from the Noto epicentre (km)", "a"),
        (axs[1], lat, "Station latitude (°N)", "b"),
    ):
        for x, p, r in zip(xv, pna, rows, strict=False):
            usud = r[0] == "USUD"
            ax.plot(
                x,
                p,
                "*" if usud else "o",
                color=ORANGE if usud else BLUE,
                ms=8 if usud else 4.5,
                mec="white",
                mew=0.6,
                zorder=3 if usud else 2,
            )
            if r[0] in CROWDED:
                continue
            ax.annotate(
                r[0], (x, p), xytext=(4, 3), textcoords="offset points", fontsize=7, color=ORANGE if usud else INK
            )
        ax.set_title(letter, loc="left", fontsize=8, fontweight="bold", color=INK)
        ax.set_xlabel(label)
    axs[1].xaxis.set_major_locator(plt.MultipleLocator(2))
    axs[0].set_ylim(bottom=5.5)
    axs[0].set_ylabel("Peak depletion in the Noto window (TECU)")
    _save(fig, name="fig3_noto_spatial")


def _station(log: str, *, line: int) -> int:
    hits = [int(m.group(1)) for ln in open(f"out/{log}.log") if (m := STATION.search(ln))]
    return hits[line]


def explainer() -> None:
    """Draw how GPS signals measure the ionosphere and how a warning rule is tested against random dates."""
    fig, (sky, rule) = plt.subplots(2, 1, figsize=(7.0, 4.8), gridspec_kw={"height_ratios": (1.15, 1)})
    sky.add_patch(Rectangle((0, 0.45), 10, 0.25, color=BLUE, alpha=0.15, lw=0))
    sky.axhline(0.05, color=INK2, lw=1.0)
    rng = np.random.default_rng(seed=7)
    dx, dy = rng.uniform(0.1, 9.9, 140), rng.uniform(0.47, 0.68, 140)
    clear = (dx < 4.9) | (dx > 9.2)
    sky.plot(dx[clear], dy[clear], ".", color=BLUE, ms=1.6, alpha=0.6)
    for sx, rxs in ((1.3, (0.5, 2.1)), (3.5, (2.7, 4.3))):
        sky.plot([sx], [0.9], marker="s", color=INK, ms=7)
        for rx in rxs:
            sky.plot([sx, rx], [0.9, 0.07], color=ORANGE, lw=1.0)
            sky.plot([rx], [0.07], marker="^", color=INK, ms=7)
    sky.text(
        5.0,
        0.575,
        "Ionosphere: a thin gas of free electrons,\nhigh above the weather",
        fontsize=7.5,
        color=BLUE,
        va="center",
        ha="left",
    )
    sky.text(2.4, 0.9, "GPS satellites", fontsize=7.5, color=INK, ha="center", va="center")
    sky.text(
        5.0,
        0.24,
        "Ground receivers time the signals. The more\nelectrons on the path, the more a signal is "
        "slowed,\nso the delay counts them: the electron content.\nMany receivers make a world map every hour.",
        fontsize=7.5,
        color=INK,
        ha="left",
        va="center",
        linespacing=1.35,
    )
    sky.set(xlim=(0, 10), ylim=(0, 0.97))
    sky.set_axis_off()
    sky.set_title("How GPS measures the ionosphere (schematic)", loc="left", fontsize=8.5, color=INK)
    t = np.linspace(0, 6.4, 400)
    tec = np.sin(t * 2.2) * 0.12 + np.sin(t * 5.1 + 1) * 0.05
    tec[(t > 4.6) & (t < 5.1)] -= 0.32 * np.sin((t[(t > 4.6) & (t < 5.1)] - 4.6) / 0.5 * np.pi)
    rule.fill_between(t, -0.2, 0.2, color=INK2, alpha=0.12, lw=0)
    rule.plot(t, tec, color=BLUE, lw=1.2)
    rule.plot([4.85], [tec[np.argmin(np.abs(t - 4.85))]], "o", color=ORANGE, ms=6)
    rule.text(0.05, 0.22, "usual range, from the days before", fontsize=7.5, color=INK2, va="bottom")
    rule.text(5.0, -0.42, "leaves the range:\nthe rule fires", fontsize=7.5, color=ORANGE, va="center", ha="left")
    rule.text(0.05, -0.5, "Electron content at one place, day by day", fontsize=7.5, color=BLUE, va="center")
    for y, head, colour in ((0.3, "Before a large quake", BLUE), (-0.3, "Random dates, same place", INK2)):
        rule.add_patch(
            FancyBboxPatch(
                (7.1, y - 0.17), 3.2, 0.34, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=colour, lw=0.9
            )
        )
        rule.text(8.7, y + 0.05, head, fontsize=7.5, color=colour, ha="center", va="center", weight="bold")
        rule.text(8.7, y - 0.08, "how often does the rule fire?", fontsize=7.5, color=INK2, ha="center", va="center")
        rule.annotate("", (7.05, y), (6.55, 0), arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 0.8})
    rule.text(
        8.7, -0.58, "A real warning fires more often\nbefore quakes", fontsize=7.5, color=INK, ha="center", va="center"
    )
    rule.set(xlim=(0, 10.4), ylim=(-0.7, 0.55))
    rule.set_axis_off()
    rule.set_title("How a warning rule is tested (schematic)", loc="left", fontsize=8.5, color=INK)
    fig.subplots_adjust(hspace=0.15)
    _save(fig, name="post_explainer")


def post() -> None:
    """Draw the post's single-panel figures into out/fig/."""
    fig, ax = plt.subplots(figsize=(5.0, 3.0), constrained_layout=True)
    for i, (stem, _title) in enumerate(STRATA):
        rows = list(csv.DictReader(open(f"out/{stem}.csv")))
        n, k = len(rows), sum(int(r["R1+q"]) for r in rows)
        ctrl = sum(float(r["ctrl_R1+q"]) for r in rows) / n
        lo, hi = _wilson(k=k, n=n)
        ax.bar(i - 0.18, k / n, width=0.34, color=BLUE)
        ax.plot([i - 0.18] * 2, [lo, hi], color=INK, lw=1)
        ax.bar(i + 0.18, ctrl, width=0.34, color=INK2)
        figstyle.label_at(ax, x=i - 0.18, y=hi + 0.03, text="before quakes", colour=BLUE, ha="center")
        figstyle.label_at(ax, x=i + 0.18, y=ctrl + 0.03, text="random windows", colour=INK2, ha="center")
    ax.set_xticks(range(len(STRATA)), labels=[t for _, t in STRATA], fontsize=7)
    ax.set(ylim=(0, 0.8), ylabel="Share with a firing of the main rule")
    _save(fig, name="post_primary")
    bars = (
        ("USUD, Noto rule", _station("i_station_rule", line=0)),
        ("MSSA, Noto rule", _station("j_mssa", line=0)),
        ("MERS, Turkish DROT rule", _station("i_drot_mers", line=0)),
    )
    fig, ax = plt.subplots(figsize=(5.0, 2.2), constrained_layout=True)
    ax.barh(range(len(bars)), [v for _, v in bars], color=BLUE, height=0.55)
    ax.axvline(6, color=INK2, lw=0.8, ls="--")
    figstyle.label_at(ax, x=6.3, y=-0.62, text="not specific from here on", colour=INK2)
    ax.set_yticks(range(len(bars)), labels=[b for b, _ in bars])
    ax.set(
        ylim=(len(bars) - 0.5, -0.85),
        xlim=(0, 20),
        xticks=range(0, 21, 5),
        xlabel="Random windows of 20 in which the rule fires",
    )
    _save(fig, name="post_station")
    rows = []
    for label, log, key in LATER:
        line = next(ln for ln in open(f"out/{log}.log") if ln.startswith(key))
        k, n, ctrl = LATER_RATE.findall(line[len(key) :])[0]
        rows.append((label, int(k) / int(n), float(ctrl)))
    fig, ax = plt.subplots(figsize=(5.0, 2.8), constrained_layout=True)
    for y, (_label, q, c) in enumerate(rows):
        ax.plot([q, c], [y, y], color=INK2, lw=0.8)
        ax.plot(q, y, "o", color=BLUE, ms=6)
        ax.plot(c, y, "o", color=INK2, ms=4)
    figstyle.label_at(ax, x=rows[2][1] - 0.03, y=2, text="before quakes", colour=BLUE, ha="right")
    figstyle.label_at(ax, x=rows[2][2] + 0.03, y=2, text="random windows", colour=INK2)
    ax.set_yticks(range(len(rows)), labels=[r[0] for r in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Share with a firing, hourly maps")
    _save(fig, name="post_later")


if __name__ == "__main__":
    _style()
    rates()
    usud()
    spatial()
    explainer()
    post()
