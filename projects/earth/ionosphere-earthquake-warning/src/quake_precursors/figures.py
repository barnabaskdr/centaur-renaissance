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
        with open(f"out/{stem}.csv") as fh:
            rows = list(csv.DictReader(fh))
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
    with open("out/k_spatial.log") as fh:
        rows = [m.groups() for ln in fh if (m := pat.match(ln))]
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


if __name__ == "__main__":
    _style()
    rates()
    usud()
    spatial()
