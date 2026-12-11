"""Draw out/fig/: each counted place-night as a mark, dawn glows hollow, places by first night, the Royal Society
report's dates marked; and the 1884 page with the Vistuk footnote (pdftoppm -r 300 of REAL-J PDF page 43, in results/).
Arguments: [SIGHTINGS]. Run with lab.py run; the deposit has no page scan, so it draws Fig. 1 alone from
data/sightings.yaml."""

import datetime as dt
import os
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import yaml
from probe_common import figstyle

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
PAGE = "out/art/tk1884-p31-043.png"
FOOTNOTE = (225, 2380, 938, 2640)  # pixel box of the starred footnote on that page, short of the column rule
TEXT = (215, 230, 1685, 2650)  # the printed block, trimming the scan's margins
WINDOW = (dt.date(1883, 10, 30), dt.date(1884, 2, 4))
# Broken axis: the Vistuk dawn, the main period and the last placed night, so the cluster is not compressed.
PANELS = ((dt.date(1883, 11, 1), dt.date(1883, 11, 1)), (dt.date(1883, 11, 18), dt.date(1883, 12, 11)),
          (dt.date(1884, 1, 31), dt.date(1884, 1, 31)))  # fmt: skip
TICKS = (dt.date(1883, 11, 1), dt.date(1883, 11, 22), dt.date(1883, 11, 29), dt.date(1883, 12, 6), dt.date(1884, 1, 31))
# Dates from Symons (1888), as quoted in the note: catalogue first sightings (pp. 297, 302-303) and Russell's chapter.
REFERENCE = (
    (dt.date(1883, 11, 20), "Constantinople, Tambow"),
    (dt.date(1883, 11, 22), "Nedanócz, Prague"),
    (dt.date(1883, 11, 25), "France, Italy (sporadic)"),
    (dt.date(1883, 11, 26), "S and W Germany"),
    (dt.date(1883, 11, 28), "Vienna, Laibach, Berlin"),
    (dt.date(1883, 11, 29), "Carinthia"),
)
DAWN = ("morning", "sunrise", "dawn")


def _x(d: dt.date) -> float:
    return float(mdates.date2num(d))


def nights(path: str) -> None:
    """Draw Fig. 1, each counted place-night by panel, from the sightings file at path."""
    rows = yaml.safe_load(Path(path).read_text())
    kept = [r for r in rows if (r.get("counted") or r.get("alt")) and r["night"] and r["night"] <= WINDOW[1]
            and any(lo <= r["night"] <= hi for lo, hi in PANELS)]  # fmt: skip
    pairs = {(r["place"], r["night"]) for r in kept}
    apart = {(r["place"], r["night"]) for r in kept if r.get("alt")}  # set apart by a reading call: hollow diamonds
    dawn = {(r["place"], r["night"]) for r in kept if any(w in str(r["time"]) for w in DAWN)}
    first = {p: min(n for q, n in pairs if q == p) for p, _ in pairs}
    places = sorted(first, key=lambda p: (first[p], p), reverse=True)
    widths = [(b - a).days + 2 for a, b in PANELS]
    fig, axs = plt.subplots(1, len(PANELS), figsize=(7.0, 3.8), sharey=True, constrained_layout=True,
                            gridspec_kw={"width_ratios": widths, "wspace": 0.02})  # fmt: skip
    for ax, (lo, hi) in zip(axs, PANELS, strict=True):
        for d, label in REFERENCE:
            if lo <= d <= hi:
                ax.axvline(_x(d), color=INK2, lw=0.8, ls="--")
                ax.annotate(label, (_x(d), -0.5), xytext=(2, 0), textcoords="offset points", fontsize=7, color="#444444",
                            rotation=90, va="bottom")  # fmt: skip
        for p, n in pairs:
            if lo <= n <= hi:
                single, early = (p, n) in apart, (p, n) in dawn
                ax.plot(_x(n), places.index(p), "D" if single else "s" if early else "o", color=ORANGE if single else BLUE,
                        mfc="white" if single or early else BLUE, ms=5 if single else 4, zorder=3)  # fmt: skip
        ax.set_xlim(_x(lo) - 1, _x(hi) + 1)
        ticks = [d for d in TICKS if lo <= d <= hi] or [lo]
        ax.set_xticks([_x(d) for d in ticks])
        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%-d %b" if lo.year == hi.year == 1883 and lo.day > 1 else "%-d %b %Y")
        )
        ax.spines["left"].set_visible(ax is axs[0])
        if ax is not axs[0]:
            ax.tick_params(axis="y", length=0)
        for edge in ([0] if ax is not axs[0] else []) + ([1] if ax is not axs[-1] else []):
            for dx in (-0.012, 0.012):  # a // break mark where the date axis skips days
                ax.plot([edge + dx - 0.01, edge + dx + 0.01], [-0.02, 0.02], transform=ax.transAxes, color=INK2, lw=0.8,
                        clip_on=False)  # fmt: skip
    axs[0].set_yticks(range(len(places)), labels=places)
    axs[0].set_ylim(-0.6, len(places) - 0.4)
    axs[len(axs) // 2].set_xlabel("Date (axis broken at //)")
    marks = (
        ("o", BLUE, BLUE, "evening glow"),
        ("s", BLUE, "white", "dawn glow"),
        ("D", ORANGE, "white", "set apart by a later call"),
    )
    handles = [plt.Line2D([], [], ls="", marker=m, color=c, mfc=f, ms=4.5, label=t) for m, c, f, t in marks]
    axs[1].legend(handles=handles, fontsize=7, loc="upper right", frameon=True, framealpha=0.95, edgecolor="none")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_nights.{ext}")
    plt.close(fig)


def vistuk() -> None:
    """Draw Fig. 2, the 1884 page crop with the Vistuk footnote."""
    left, top, right, bottom = TEXT
    page = plt.imread(PAGE)[top:bottom, left:right]
    x0, y0, x1, y1 = FOOTNOTE[0] - left, FOOTNOTE[1] - top, FOOTNOTE[2] - left, FOOTNOTE[3] - top
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": (1, 1.2)})
    axs[0].imshow(page, cmap="gray")
    axs[0].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=ORANGE, lw=1.4))
    axs[0].set_title("a  Természettudományi Közlöny 16 (1884), p. 31", loc="left", fontsize=8, color=INK)
    axs[1].imshow(page[y0:y1, x0:x1], cmap="gray")
    axs[1].set_title("b  The editor's footnote", loc="left", fontsize=8, color=INK)
    for ax in axs:
        ax.set_axis_off()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig2_vistuk.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    nights(path=sys.argv[1] if len(sys.argv) > 1 else "data/sightings.yaml")
    if Path(PAGE).exists():
        vistuk()
