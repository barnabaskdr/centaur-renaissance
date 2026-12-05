"""Draw the Substack post's figures for the Hungarian press aurora supplement from the probe's data into out/fig/.

Run from the probe folder through lab.py; the loaders mirror analysis/site_catalogue.py, storm_rerank_aah.py and
moon_and_aa_at_sightings.py, copied rather than imported so those stay as released. Prints every number it shows."""

import re
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib as mpl
import numpy as np
import yaml
from matplotlib.axes import Axes
from probe_common import figstyle
from probe_common.figstyle import BLUE, FAINT, GREEN, INK, INK2, ORANGE

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend is set first

DEEP, FIG = Path("dl/data/deep"), Path("out/fig")
CET_FROM = date(1891, 10, 1)  # Hungary's railways took Central European Time from this day
STORM_NT = 60  # the aa* list's storm threshold
HOUR = re.compile(r"(\d{1,2})(?::(\d\d))?(?:-\d{1,2})?\s*(am|pm)")
# The paper's recall check: Réthly and Berkes's aurora places the snippet reading found, of those listed, per storm.
RECALL = [("October 1882", 1, 2), ("August 1892", 1, 1), ("September 1898", 2, 4), ("November 1905", 5, 16)]
# Southernmost European aurora per storm: Love (2018) and Silverman (1995) under the frozen edge test, Silverman's
# catalogue for the post hoc comparison (paper, The visibility edge; latitudes of town centres).
EDGES = {
    "1882-11-16": ("Rome", 41.9, True),
    "1909-09-24": ("Bagnères-de-Bigorre", 43.1, True),
    "1882-10-01": ("Florence", 43.77, False),
    "1892-08-11": ("Trieste", 45.65, False),
    "1898-09-08": ("Moulins", 46.57, False),
    "1903-10-30": ("Bamberg", 49.89, False),
    "1892-02-12": ("Villeneuve-sur-Allier", 46.66, False),
    "1905-11-14": ("Zemianske Podhradie", 48.85, False),
}
RED_GLOW = "#C0392B"  # the aurora's high red light in the explainer, apart from the data palette
MONTHS = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _rows(name: str) -> list[dict]:
    return yaml.safe_load(Path(f"data/{name}.yaml").read_text(encoding="utf-8"))


def _places() -> dict[str, dict]:
    return yaml.safe_load(Path("data/places.yaml").read_text(encoding="utf-8"))


def _counted() -> list[dict]:
    return [r for r in _rows("sightings") if r["counted"]]


# aastar.lst.v12 rows of 1873-1918: onset date and aa* maximum, largest first.
def _storms() -> list[tuple[date, int]]:
    out = []
    for line in (DEEP / "aastar.lst.v12").read_text().splitlines():
        m = re.match(r"(\d{4})/(\d\d)/(\d\d)\s+\d{4}\s+\S+\s+\S+\s+\d{4}/\d\d/\d\d\s+\d{4}\s+\d+\s+(\d+)", line)
        if m and 1873 <= int(m[1]) <= 1918:
            out.append((date(int(m[1]), int(m[2]), int(m[3])), int(m[4])))
    return sorted(out, key=lambda s: -s[1])


# aah_3h.txt rows: year, month, day, mid-interval hour (1.5 ... 22.5), year fraction, aaH, ...
def _aah() -> dict[datetime, float]:
    vals = {}
    for line in (DEEP / "aah_3h.txt").read_text().splitlines():
        f = line.split()
        if len(f) >= 6 and f[0].isdigit() and 1890 <= int(f[0]) <= 1893:
            vals[datetime(int(f[0]), int(f[1]), int(f[2]), int(float(f[3]) - 1.5))] = float(f[5])
    return vals


# The sighting's printed hour (9:30 pm where none) in UT, as moon_and_aa_at_sightings.py reads it.
def _ut(row: dict, *, lon: float) -> datetime:
    night = date.fromisoformat(str(row["night"]))
    m = HOUR.search(row["time"] or "")
    hh, mm = (int(m[1]) % 12 + (12 if m[3] == "pm" else 0), int(m[2] or 0)) if m else (21, 30)
    day = night + timedelta(days=1) if m and m[3] == "am" else night
    offset_h = 1.0 if night >= CET_FROM else lon / 15
    return datetime(day.year, day.month, day.day, hh, mm) - timedelta(hours=offset_h)


# A curtain of aurora at angle THETA on the Earth arc: green low, red high (heights not to scale).
def _curtain(ax: Axes, *, theta: float, radius: float, alpha: float) -> None:
    for lo, hi, colour in ((0.05, 0.16, GREEN), (0.16, 0.34, RED_GLOW)):
        for dt in np.linspace(-0.035, 0.035, 5):
            t = theta + dt
            r = np.array([radius + lo, radius + hi])
            ax.plot(r * np.sin(t), r * np.cos(t), color=colour, lw=2.2, alpha=alpha, solid_capstyle="butt")


# Text in a rounded box, the pipeline step's look.
def _box(ax: Axes, *, x: float, y: float, text: str, colour: str) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=7.5,
        color=INK,
        linespacing=1.3,
        bbox={"boxstyle": "round,pad=0.5", "fc": "white", "ec": colour, "lw": 1.0},
    )


def explainer() -> None:
    """Draw why Hungary sees an aurora only in a large storm, and how the press becomes a list of sites."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 4.6), layout="constrained", height_ratios=[2.6, 1])
    radius, hu, north = 4.0, -0.42, 0.42
    arc = np.linspace(-0.75, 0.75, 200)
    top.fill_between(radius * np.sin(arc), radius * np.cos(arc), radius * np.cos(0.75) - 0.6, color="#e6e6e6", lw=0)
    top.plot(radius * np.sin(arc), radius * np.cos(arc), color=INK2, lw=0.8)
    _curtain(top, theta=north, radius=radius, alpha=0.35)
    _curtain(top, theta=-0.02, radius=radius, alpha=0.95)
    eye = (radius * np.sin(hu), radius * np.cos(hu))
    top.plot(*eye, marker="o", color=BLUE, ms=6)
    top.text(eye[0], eye[1] - 0.22, "Hungary", color=BLUE, fontsize=8, ha="center", va="top")
    top.text(
        radius * np.sin(north),
        radius * np.cos(north) - 0.22,
        "far north",
        color=INK2,
        fontsize=8,
        ha="center",
        va="top",
    )
    red_top = ((radius + 0.3) * np.sin(-0.02), (radius + 0.3) * np.cos(-0.02))
    top.annotate("", xy=red_top, xytext=eye, arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 0.9, "ls": "--"})
    top.text(
        -1.05,
        4.12,
        "line of sight: a red glow\nlow in the northern sky,\noften taken for a fire",
        color=BLUE,
        fontsize=7.5,
        ha="right",
        va="center",
    )
    top.text(1.75, 4.58, "quiet nights: the aurora\nstays over the far north", color=INK2, fontsize=7.5, va="center")
    top.text(0.25, 4.62, "a large storm\npushes it south", color=RED_GLOW, fontsize=7.5, ha="left", va="bottom")
    top.annotate("", xy=(0.15, 4.3), xytext=(1.5, 4.3), arrowprops={"arrowstyle": "-|>", "color": RED_GLOW, "lw": 1.2})
    top.text(0.2, 4.16, "red light high up,\ngreen lower down", color=INK2, fontsize=6.5, ha="left", va="center")
    top.text(-2.9, 2.85, "south", color=INK2, fontsize=7, ha="left")
    top.text(2.9, 2.85, "north", color=INK2, fontsize=7, ha="right")
    top.set_xlim(-3.0, 3.0)
    top.set_ylim(2.75, 4.85)
    top.set_aspect("equal")
    top.axis("off")
    top.set_title("Why an aurora over Hungary means a large geomagnetic storm (not to scale)")
    steps = [
        ("Take the forty\nlargest storms", INK2),
        ("Search the old\npress for four\nspellings of\n“northern light”", INK2),
        ("Read each article:\nan aurora seen\nthere, inside the\nKingdom of Hungary", INK2),
        ("Check each place\nagainst the national\ncatalogue", BLUE),
    ]
    xs = [0.1, 0.37, 0.64, 0.9]
    for x, (text, colour) in zip(xs, steps, strict=True):
        _box(bottom, x=x, y=0.6, text=text, colour=colour)
    for left, right in zip(xs, xs[1:], strict=False):
        mid = (left + right) / 2
        bottom.annotate(
            "",
            xy=(mid + 0.03, 0.6),
            xytext=(mid - 0.03, 0.6),
            arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 0.9},
        )
    bottom.text(
        0.5,
        0.0,
        "dropped on the way: figures of speech, reprints, forecasts, reports from abroad",
        color=INK2,
        fontsize=7.5,
        ha="center",
    )
    bottom.set_xlim(0, 1)
    bottom.set_ylim(0, 1)
    bottom.axis("off")
    bottom.set_title("How the old newspapers become a list of aurora sites")
    fig.savefig(FIG / "post_explainer.png")


def storms() -> None:
    """Draw the forty largest storms by aa*, marking which gain a press site and which the catalogue lists."""
    top = _storms()[:40]
    counted = _counted()
    rethly = {str(r["storm"]) for r in _rows("rethly_sites")}
    own = {str(r["storm"]) for r in counted if r["report"] == "own"}
    any_site = {str(r["storm"]) for r in counted}
    fig, ax = plt.subplots(figsize=(7.0, 3.4), layout="constrained")
    for i, (onset, aa) in enumerate(top, start=1):
        key = onset.isoformat()
        colour = BLUE if key in own else ORANGE if key in any_site else FAINT
        ax.bar(i, aa, color=colour, width=0.75)
        if key in rethly:
            ax.plot(i, aa + 14, marker="v", color=INK, ms=4)
        if key in any_site:
            ax.text(
                i,
                aa + (28 if key in rethly else 10),
                f"{MONTHS[onset.month]} {onset.year}",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=INK,
            )
        print(
            f"storm rank {i:2d} {key} aa* {aa}: sites {sum(str(r['storm']) == key for r in counted)}, "
            f"own-town {key in own}, in Réthly and Berkes {key in rethly}"
        )
    figstyle.label_at(ax, x=21, y=330, text="gains a site from the town's own paper", colour=BLUE)
    figstyle.label_at(ax, x=21, y=305, text="gains a site only from a correspondent", colour=ORANGE)
    figstyle.label_at(ax, x=21, y=280, text="no new site", colour=INK2)
    ax.plot(21.2, 255, marker="v", color=INK, ms=4)
    figstyle.label_at(ax, x=21.2, y=255, text="the national catalogue has an entry", colour=INK)
    ax.axvline(10.5, color=INK2, lw=0.6, ls=(0, (3, 3)))
    ax.text(10.3, 395, "ten largest", color=INK2, fontsize=7, ha="right")
    ax.set_xlim(0.3, 40.7)
    ax.set_ylim(0, 470)
    ax.set_xticks([1, 10, 20, 30, 40])
    ax.set_xlabel("Storm rank, 1873–1918")
    ax.set_ylabel("aa* maximum (nT)")
    ax.set_title("The forty largest geomagnetic storms of 1873–1918, and which gained a site from the press")
    fig.savefig(FIG / "post_storms.png")


def activity() -> None:
    """Draw three-hourly aaH through the two 1892 storms with each counted sighting's hour."""
    aah, places, counted = _aah(), _places(), _counted()
    panels = [
        ("1892-02-12", datetime(1892, 2, 12), datetime(1892, 2, 18)),
        ("1892-08-11", datetime(1892, 8, 11), datetime(1892, 8, 15)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), layout="constrained", sharey=True)
    for ax, (storm, t0, t1) in zip(axes, panels, strict=True):
        times = sorted(t for t in aah if t0 <= t < t1)
        x = [(t - t0).total_seconds() / 86400 for t in times]
        ax.stairs([aah[t] for t in times], [*x, x[-1] + 0.125], color=INK2, lw=0.9)
        ax.axhline(STORM_NT, color=ORANGE, lw=0.7, ls=(0, (3, 3)))
        sites = sorted((_ut(r, lon=places[r["place"]]["lon"]), r["place"]) for r in counted if str(r["storm"]) == storm)
        for k, (ut, place) in enumerate(sites):
            start = datetime(ut.year, ut.month, ut.day, ut.hour - ut.hour % 3)
            peak = max(aah[start - timedelta(hours=3 * j)] for j in range(3))
            quiet = peak < STORM_NT
            xs = (ut - t0).total_seconds() / 86400
            ax.axvline(xs, color=ORANGE if quiet else BLUE, lw=0.8)
            ax.text(xs + 0.05, 640 - 45 * k, place, color=ORANGE if quiet else BLUE, fontsize=7, va="center")
            print(f"aaH {storm} {place}: {ut:%Y-%m-%d %H:%M} UT, highest aaH in its bin and two before {peak:.0f} nT")
        days = range((t1 - t0).days + 1)
        ax.set_xticks(list(days), [f"{(t0 + timedelta(days=d)).day}" for d in days])
        ax.set_xlim(0, (t1 - t0).days)
        ax.set_xlabel(f"{MONTHS[t0.month]} 1892, day (UT)")
        ax.set_title(f"Storm of {t0.day} {MONTHS[t0.month]} 1892")
    axes[0].set_ylabel("Homogenised aa, 3-hourly (nT)")
    axes[0].set_ylim(0, 700)
    axes[0].text(0.05, STORM_NT + 15, "storm level", color=ORANGE, fontsize=7)
    fig.savefig(FIG / "post_activity_1892.png")


def recall() -> None:
    """Draw how many of the catalogue's aurora places the snippet search found, per storm."""
    fig, ax = plt.subplots(figsize=(7.0, 2.2), layout="constrained")
    y = np.arange(len(RECALL))[::-1]
    for yi, (name, found, listed) in zip(y, RECALL, strict=True):
        ax.barh(float(yi), listed, color=FAINT, height=0.6)
        ax.barh(float(yi), found, color=BLUE, height=0.6)
        ax.text(listed + 0.2, float(yi), f"{found} of {listed}", va="center", fontsize=7.5, color=INK)
        print(f"recall {name}: {found} of {listed}")
    print(f"recall total: {sum(f for _, f, _ in RECALL)} of {sum(n for _, _, n in RECALL)}")
    ax.set_yticks(y, [n for n, _, _ in RECALL])
    ax.set_xlim(0, 18)
    ax.set_xlabel("Aurora places in the national catalogue")
    figstyle.label_at(ax, x=5.0, y=0.0, text="found by the search", colour=BLUE)
    figstyle.label_at(ax, x=12.0, y=0.0, text="missed", colour=INK)
    ax.set_title("The search found only 9 of the catalogue's 23 places in the storms it already lists")
    fig.savefig(FIG / "post_recall.png")


def edges() -> None:
    """Draw each storm's Hungarian site latitudes against the southernmost European aurora on record."""
    places, counted = _places(), _counted()
    order = sorted(EDGES, key=lambda s: -next(r["aa"] for r in counted if str(r["storm"]) == s))
    fig, ax = plt.subplots(figsize=(7.0, 3.6), layout="constrained")
    for yi, storm in zip(range(len(order))[::-1], order, strict=True):
        lats = sorted(places[r["place"]]["lat"] for r in counted if str(r["storm"]) == storm)
        name, edge, frozen = EDGES[storm]
        ax.scatter(lats, [yi] * len(lats), s=22, color=BLUE, zorder=3)
        ax.plot([edge, edge], [yi - 0.32, yi + 0.32], color=INK if frozen else ORANGE, lw=2.2)
        ax.text(edge - 0.12, yi + 0.38, name, color=INK if frozen else ORANGE, fontsize=6.5, ha="right")
        print(f"edge {storm}: Hungarian sites {lats[0]:.2f}-{lats[-1]:.2f} N, {name} {edge} N, frozen test {frozen}")
    d = [date.fromisoformat(s) for s in order]
    ax.set_yticks(list(range(len(order)))[::-1], [f"{MONTHS[x.month]} {x.year}" for x in d])
    ax.set_xlim(41.0, 50.6)
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.set_xlabel("Latitude (°N), south to the left")
    figstyle.label_at(ax, x=49.3, y=len(order) - 1, text="Hungarian\npress sites", colour=BLUE)
    ax.text(
        41.1,
        1.5,
        "black: the test set in\nadvance (published edge)\norange: Silverman's\ncatalogue, after the fact",
        color=INK2,
        fontsize=6.5,
        va="center",
    )
    ax.set_title("Hungarian sites against the southernmost European aurora each storm had on record")
    fig.savefig(FIG / "post_edges.png")


def main() -> None:
    """Draw every post figure into out/fig/."""
    figstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    for draw in (explainer, storms, activity, recall, edges):
        draw()
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()
