"""Draw the note's figure into out/fig/: where the 847 dated individuals lie, by whether a 10 km herbivore baseline
screens them and whether the frozen line flags them, and the screened individuals' excess against that line.
The table is built as flag_list.py builds it, copied since that script's sha256 is pinned in probe.md.
Arguments: HAND_DIR. Run with lab.py run and the plots group."""

import json
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from probe_common import figstyle

from nitrogen_offset_flags.linked_individuals import SAME_BP, SAME_KM, cima, isoarch
from nitrogen_offset_flags.near_baseline_flags import FLAG_PERMIL, excess, herbivores, organic

OUT, LAND = "out/fig", "dl/ne_50m_land.geojson"  # Natural Earth 1:50m land, v5.1.2
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
CONTROL = re.compile(r"control: PASS \((\d+) of (\d+) flagged")
MYVATN = re.compile(r"Lake Mývatn, frozen 10 km rule: (\d+) of (\d+) screened flagged")
SPACING = re.compile(r"spacing ([\d.]+) ‰: (\d+) of (\d+) flagged")
TARGET = re.compile(r"(\d+) individuals, (\d+) with a baseline, (\d+) flagged")
COAST = re.compile(r"coast (No|Yes): (\d+) screened at \d+ sites, (\d+) flagged")
PFLAG = re.compile(r"^\s*(\S.*?)\s+(\d+\.0)\s+([\d.]+)\s+([\d.]+)$", re.M)
SITE = {
    "London. St. Stephen's Chapel": "Westminster",
    "Copenhagen. Town Hall Square": "Copenhagen",
    "Malles Maso Pauli": "Malles",
    "Stará Boleslav": "Stará Boleslav",
}


def _table(hand: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    herb, n15 = herbivores(hand=hand, x=x), organic(x=x)
    b = cima(hand=hand)
    b = pd.DataFrame({"lat": b["lat"], "lon": b["lon"], "bp": b["bp"], "n15": b["n15"]})
    i = isoarch(hand=hand)
    i = pd.DataFrame(
        {"lat": i["Latitude"], "lon": i["Longitude"], "bp": i["bp"], "n15": i["Material identifier"].map(n15)}
    ).dropna(subset=["lat", "lon", "bp", "n15"])
    dup = [
        bool(
            (
                (np.hypot(b["lat"] - la, (b["lon"] - lo) * np.cos(np.radians(la))) * 111 < SAME_KM)
                & ((b["bp"] - bp).abs() <= SAME_BP)
            ).any()
        )
        for la, lo, bp in zip(i["lat"], i["lon"], i["bp"], strict=True)
    ]
    t = pd.concat([b, i[~np.array(dup, bool)]], ignore_index=True)
    t["excess"] = excess(h=t, herb=herb)
    return t, herb


def _land(ax: Axes) -> None:
    for f in json.loads(Path(LAND).read_text())["features"]:
        g = f["geometry"]
        for poly in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            ring = np.array(poly[0])
            ax.fill(ring[:, 0], ring[:, 1], color="#f4f4f4", ec="#c8c8c8", lw=0.3, zorder=0)


def screen(hand: Path) -> None:
    """Draw the map of screened and flagged individuals beside their excess against the flag line."""
    t, herb = _table(hand=hand)
    none, base = t[t["excess"].isna()], t[t["excess"].notna()]
    flag = base[base["excess"] >= FLAG_PERMIL]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), width_ratios=(1.25, 1), constrained_layout=True)
    ax = axs[0]
    _land(ax=ax)
    ax.plot(herb["lon"], herb["lat"], ".", color="#777777", ms=1, alpha=0.5, label=f"herbivore values ({len(herb):,})")
    ax.plot(none["lon"], none["lat"], "o", mfc="none", mec=INK2, ms=3, mew=0.6, label=f"no baseline ({len(none)})")
    ax.plot(base["lon"], base["lat"], "o", color=BLUE, ms=3, label=f"screened ({len(base)})")
    ax.plot(flag["lon"], flag["lat"], "D", color=ORANGE, mec=INK, mew=0.5, ms=5, label=f"flagged ({len(flag)})")
    ax.set_xlim(-25, 35)
    ax.set_ylim(34, 68)
    ax.set_aspect(1 / np.cos(np.radians(50)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, handletextpad=0.2)
    ax.set_title("a  Dated individuals after 500 CE", loc="left", fontsize=8, color=INK)
    ax = axs[1]
    ax.hist(base["excess"], bins=np.arange(-8, 5.5, 0.5), color=BLUE, alpha=0.85)
    ax.axvline(FLAG_PERMIL, color=ORANGE, lw=1.2, ls="--")
    ax.set_xlabel("δ¹⁵N minus (local herbivore median + 6‰) (‰)")
    ax.set_ylabel("Individuals")
    ax.set_title("b  Excess of the screened individuals", loc="left", fontsize=8, color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_screen.{ext}")
    plt.close(fig)


def _save(fig: Figure, *, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


def _share(*, k: int, n: int) -> tuple[float, float, float]:
    p = k / n
    z, d = 1.96, 1 + 1.96**2 / n
    mid, half = (p + z**2 / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return 100 * p, 100 * (mid - half), 100 * (mid + half)


# A labelled rounded box centred on (x, y) in data units.
def _box(ax: Axes, *, x: float, y: float, text: str, colour: str) -> None:
    bbox = {"boxstyle": "round,pad=0.4", "fc": "white", "ec": colour, "lw": 1.1}
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=INK, bbox=bbox)


def _arrow(ax: Axes, *, start: tuple[float, float], end: tuple[float, float], colour: str) -> None:
    style = {"arrowstyle": "-|>", "color": colour, "lw": 1.1, "shrinkA": 12, "shrinkB": 12}
    ax.annotate("", xy=end, xytext=start, arrowprops=style)


def explainer() -> None:
    """Draw how lake carbon makes a fish eater's date too old, and how the nitrogen screen reads a diet."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.5), width_ratios=(1.1, 1), constrained_layout=True)
    a.set_xlim(0, 10)
    a.set_ylim(0, 10.4)
    a.set_axis_off()
    a.set_title("a  Where the carbon comes from", loc="left", fontsize=8, color=INK)
    chains = (
        (2.5, BLUE, "air, carbon-14\nkept topped up", "grass", "cattle and sheep", "person eating\nland food"),
        (
            7.5,
            ORANGE,
            "lake water, old carbon\nwith less carbon-14",
            "water plants",
            "fish",
            "person eating\nmuch fish",
        ),
    )
    for x, c, *steps in chains:
        ys = (9.0, 6.9, 5.0, 2.9)
        for y, text in zip(ys, steps, strict=True):
            _box(a, x=x, y=y, text=text, colour=c)
        for y0, y1 in zip(ys, ys[1:], strict=False):
            _arrow(a, start=(x, y0), end=(x, y1), colour=c)
    a.text(2.5, 0.9, "bone dates true", ha="center", fontsize=9.5, color=BLUE, weight="bold")
    a.text(7.5, 0.9, "bone dates too old", ha="center", fontsize=9.5, color=ORANGE, weight="bold")

    b.set_xlim(0, 10)
    b.set_ylim(-1.5, 11.5)
    b.set_axis_off()
    b.set_title("b  How the screen reads nitrogen-15", loc="left", fontsize=8, color=INK)
    b.annotate("", xy=(0.7, 11.2), xytext=(0.7, -1.2), arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 0.9})
    b.text(0.2, 5.0, "δ¹⁵N in bone collagen", rotation=90, ha="center", va="center", fontsize=8.5, color=INK2)
    rng = np.random.default_rng(seed=3)
    groups = (
        (0.0, INK2, "plant-eating animals\nnearby, their median\nis the baseline"),
        (6.0, BLUE, "people eating only\ntheir meat, near\nbaseline + 6‰"),
        (9.6, ORANGE, "fish eaters"),
    )
    for y, c, name in groups:
        b.plot(rng.uniform(1.3, 3.6, 9), y + rng.normal(0, 0.4, 9), "o", color=c, ms=4, alpha=0.85)
        b.text(4.4, y, name, va="center", fontsize=8.5, color=c)
    for y in (0.0, 6.0):
        b.plot([1.1, 4.0], [y, y], color=INK2, lw=1, ls=":")
    b.plot([1.1, 4.0], [8.0, 8.0], color=ORANGE, lw=1, ls="--")
    b.text(4.4, 8.0, "flag line, 2‰ higher", va="center", fontsize=8.5, color=ORANGE)
    _save(fig, name="post_explainer")


def post() -> None:
    """Draw the Substack post's explainer and four data figures from the logged outputs."""
    explainer()
    flags = Path("out/flags_dedup.log").read_text()
    audit = Path("out/referee_audit_dedup.log").read_text()
    uncert = Path("out/referee_uncert_dedup.log").read_text()
    inland = Path("out/referee_inland_dedup.log").read_text()

    k_s, n_s = (int(v) for v in CONTROL.findall(flags)[0])
    k_m, n_m = (int(v) for v in MYVATN.findall(audit)[0])
    fig, ax = plt.subplots(figsize=(5.0, 2.2), constrained_layout=True)
    controls = [
        ("Control set, mostly Shamanka II,\nLake Baikal (prehistoric, in advance)", k_s, n_s, BLUE),
        ("Lake Mývatn, Iceland\n(medieval, checked after)", k_m, n_m, ORANGE),
    ]
    for i, (_label, k, n, c) in enumerate(controls):
        p, lo, hi = _share(k=k, n=n)
        ax.plot([lo, hi], [i, i], color=c, lw=1.6)
        ax.plot(p, i, "o", color=c, ms=7)
        figstyle.label_at(ax=ax, x=hi + 2, y=i, text=f"{k} of {n}", colour=c)
    ax.axvline(50, color=INK2, lw=1, ls="--")
    ax.set_yticks([0, 1], [c[0] for c in controls])
    ax.set_ylim(1.6, -0.6)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Known fish eaters flagged (%)")
    _save(fig, name="post_controls")

    rows = [(re.sub(r"\s+", " ", a).strip(), float(b), float(e), float(q)) for a, b, e, q in PFLAG.findall(uncert)]
    rows = sorted(rows[:10], key=lambda r: r[3])
    fig, ax = plt.subplots(figsize=(5.0, 3.0), constrained_layout=True)
    for i, (site, bp, _e, q) in enumerate(rows):
        name = SITE.get(site, "Hofstaðir")
        c = ORANGE if name == "Hofstaðir" else BLUE
        ax.barh(i, 100 * q, color=c, height=0.6)
        ax.text(100 * q + 1, i, f"{100 * q:.0f}%", va="center", fontsize=7, color=INK)
        ax.text(-1, i, f"{name}, {bp:.0f} BP", va="center", ha="right", fontsize=7, color=INK)
    ax.axvline(50, color=INK2, lw=1, ls="--")
    ax.set_yticks([])
    ax.set_xlim(0, 110)
    ax.set_xlabel("Resampled baselines in which the date stays flagged (%)")
    _save(fig, name="post_robust")

    sp = [(float(a), int(b)) for a, b, _n in SPACING.findall(uncert)]
    fig, ax = plt.subplots(figsize=(5.0, 2.6), constrained_layout=True)
    ax.plot([a for a, _ in sp], [b for _, b in sp], "o-", color=BLUE)
    for a, b in sp:
        ax.text(a + 0.08, b + 3, str(b), fontsize=7, color=INK)
    ax.plot([6.0], [dict(sp)[6.0]], "o", color=ORANGE, ms=8)
    figstyle.label_at(ax=ax, x=5.2, y=40, text="frozen spacing, 6‰", colour=ORANGE)
    ax.set_xlabel("Assumed diet-to-collagen δ¹⁵N spacing (‰)")
    ax.set_ylabel(f"Flagged of {SPACING.findall(uncert)[0][2]} screened")
    _save(fig, name="post_spacing")

    _n, n_t, k_t = (int(v) for v in TARGET.findall(flags)[-1])
    co = {w: (int(n), int(k)) for w, n, k in COAST.findall(inland)}
    bars = [
        ("Dated, after 500 CE", k_t, n_t, ORANGE),
        ("Medieval, inland", co["No"][1], co["No"][0], BLUE),
        ("Medieval, coastal", co["Yes"][1], co["Yes"][0], BLUE),
    ]
    fig, ax = plt.subplots(figsize=(5.0, 2.2), constrained_layout=True)
    for i, (_label, k, n, c) in enumerate(bars):
        p, lo, hi = _share(k=k, n=n)
        ax.plot([lo, hi], [i, i], color=c, lw=1.6)
        ax.plot(p, i, "o", color=c, ms=7)
        figstyle.label_at(ax=ax, x=hi + 0.4, y=i, text=f"{k} of {n:,}", colour=c)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.set_ylim(len(bars) - 0.4, -0.6)
    ax.set_xlim(0, 13)
    ax.set_xlabel("Screened individuals flagged (%)")
    _save(fig, name="post_rates")


if __name__ == "__main__":
    figstyle.apply()
    if sys.argv[1] == "post":
        post()
    else:
        screen(hand=Path(sys.argv[1]))
