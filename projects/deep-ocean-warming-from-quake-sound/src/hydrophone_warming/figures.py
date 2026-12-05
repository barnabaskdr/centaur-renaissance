"""Draw the note's figures into out/fig/. Figure 1: the Nias-box pairs' path-mean warming against the years between
events, net of the yearly cycle, with the seismic and Argo trends, and both yearly cycles. Figure 2: a map of the pairs
and the path to H08, and one pair's T waves. The post_* PNGs add the cycles alone, Argo's cycle by depth and the trend's
variants (out/referee_*.log). Run from the probe folder: python -m hydrophone_warming.figures"""

import io
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth
from probe_common import figstyle

from hydrophone_warming.warming.template_matching import NIAS, NIAS_BOX, S_PER_K, _db, _hyd_coords, _ols, _pairs_fit
from hydrophone_warming.warming.template_matching import OUT as TM

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
GREEN, SKY, TAN = "#009E73", "#56B4E9", "#c9b48a"
ARGO = re.compile(r"trend \+([\d.]+) .*annual amplitude ([\d.]+) mK, warmest month ([\d.]+)")
SEISMIC = re.compile(r"annual ([\d.]+) mK, warmest ([\d.]+)")
CYCLE = re.compile(r"^Nias box: .*cycle ([\d.]+) mK \(cluster bootstrap 95% ([\d.]+) to ([\d.]+)\)", re.M)
BAND = re.compile(r"^(\d+-\d+) dbar: Argo .*cycle ([\d.]+) mK peaking", re.M)
VARIANT = re.compile(
    r"^(.+?): (\d+) rows, \d+ clusters: ([+-][\d.]+) \+- [\d.]+ mK/yr \(95% ([+-][\d.]+) to ([+-][\d.]+)\)", re.M
)


def warming() -> None:
    """Draw figure 1, the Nias-box path-mean warming against years between events, with both yearly cycles."""
    g = _pairs_fit(NIAS_BOX)
    r = _ols(g)
    y = g.delay.values * r["lref"] / g.dist.values
    w = 2 * np.pi
    t1, t2, b = r["t1"], r["t2"], r["beta"]
    season = b[1] * (np.sin(w * t2) - np.sin(w * t1)) + b[2] * (np.cos(w * t2) - np.cos(w * t1))
    mk = 1000 / S_PER_K
    log = open("out/argo.log").read()
    a_trend, a_amp, a_peak = (float(x) for x in ARGO.findall(log)[0])
    s_amp, s_peak = (float(x) for x in SEISMIC.findall(log)[0])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
    ax = axs[0]
    ax.plot(t2 - t1, (y - season) * mk, "o", color=BLUE, ms=3.5, alpha=0.8)
    span = np.array([0, (t2 - t1).max()])
    ax.plot(span, b[0] * mk * span, color=BLUE, lw=1.5, label=f"Seismic fit, {b[0] * mk:+.1f} mK/yr")
    ax.plot(span, a_trend * span, color=ORANGE, lw=1.5, ls="--", label=f"Argo 500–1500 dbar, {a_trend:+.1f} mK/yr")
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlabel("Years between the two earthquakes")
    ax.set_ylabel("Path-mean warming, net of\nthe yearly cycle (mK)")
    ax.set_title("a  55 repeating pairs", loc="left", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    m = np.linspace(0, 12, 200)
    for amp, peak, colour, ls, name in (
        (s_amp, s_peak, BLUE, "-", "Seismic"),
        (a_amp, a_peak, ORANGE, "--", "Argo 500–1500 dbar"),
    ):
        ax.plot(m, amp * np.cos(w * (m - peak) / 12), color=colour, ls=ls, lw=1.5, label=name)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xticks([0.5, 3.5, 6.5, 9.5], labels=["Jan", "Apr", "Jul", "Oct"])
    ax.set_xlim(0, 12)
    ax.set_xlabel("Month")
    ax.set_ylabel("Fitted yearly cycle (mK)")
    ax.set_title("b  Yearly cycle", loc="left", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_warming.{ext}")
    plt.close(fig)


def _t_wave(eid: str, *, t0: UTCDateTime, tt: float) -> tuple[np.ndarray, np.ndarray]:
    row = _db().execute("select data from wf where key = ?", (f"t/H08S1/{eid}",)).fetchone()
    tr = read(io.BytesIO(row[0]))[0]
    tr.detrend("demean")
    tr.taper(0.02)
    tr.filter("bandpass", freqmin=1.5, freqmax=2.5, corners=4, zerophase=True)
    s = tr.slice(t0 + tt - 20, t0 + tt + 180)
    return s.times() - 20, s.data / np.abs(s.data).max()


def setting() -> None:
    """Draw figure 2, the map of the pairs and the path to H08, and one pair's T waves."""
    g = _pairs_fit(NIAS_BOX)
    ev = pd.read_csv(TM / "catalogue_tm.csv").set_index("id")
    ids = sorted(set(g.ia) | set(g.ib))
    h = _hyd_coords()["H08S1"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), constrained_layout=True, width_ratios=[1.1, 0.8, 1.3])
    x0, x1, y0, y1 = NIAS_BOX[2], NIAS_BOX[3], NIAS_BOX[0], NIAS_BOX[1]
    e = ev.loc[ids]
    ax = axs[0]
    ax.plot([NIAS[1], h[1]], [NIAS[0], h[0]], color=INK2, lw=0.8, ls=":")
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=BLUE, lw=0.9)
    ax.plot(h[1], h[0], "^", color=ORANGE, ms=6)
    ax.annotate(
        "H08 south\n(Diego Garcia)",
        (h[1], h[0]),
        xytext=(2, 8),
        textcoords="offset points",
        fontsize=7,
        ha="left",
        va="bottom",
        color=INK,
    )
    ax.annotate("Nias box", (x1, y1), xytext=(0, 3), textcoords="offset points", fontsize=7, ha="right", color=INK)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("a  Path to H08", loc="left", fontsize=8, color=INK)
    ax.set_xlim(70, 100)
    ax.set_ylim(-9, 6)
    ax.set_aspect("equal")
    ax = axs[1]
    for _, r in g.iterrows():
        a, b = ev.loc[r.ia], ev.loc[r.ib]
        ax.plot([a.longitude, b.longitude], [a.latitude, b.latitude], color=BLUE, lw=0.6, alpha=0.6)
    ax.plot(e.longitude, e.latitude, "o", ms=2.5, color=BLUE, mfc="white", mew=0.7)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)")
    ax.set_title(f"b  Nias box, {len(ids)} events", loc="left", fontsize=8, color=INK)
    ax = axs[2]
    r = g.loc[(g.t2.map(UTCDateTime) - g.t1.map(UTCDateTime)).idxmax()]
    a = ev.loc[r.ia]
    tt = gps2dist_azimuth(a.latitude, a.longitude, *h)[0] / 1000 / 1.51
    for eid, colour, off in ((r.ia, INK, 0.0), (r.ib, BLUE, -2.2)):
        x, y = _t_wave(eid, t0=UTCDateTime(ev.loc[eid].time), tt=tt)
        ax.plot(x, y + off, color=colour, lw=0.5, label=str(ev.loc[eid].time)[:10])
    ax.set_yticks([])
    ax.set_xlabel("Seconds after the predicted T arrival (1.51 km/s)")
    ax.set_title("c  One pair's T waves at H08S1, 1.5–2.5 Hz", loc="left", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig2_setting.{ext}")
    plt.close(fig)


def _save(fig, *, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


def explainer() -> None:
    """Draw the post's sketch of the method: twin quakes, their sound across the ocean and its arrival shift."""
    fig, (sea, arr) = plt.subplots(1, 2, figsize=(7.0, 3.2), constrained_layout=True, width_ratios=(2.4, 1))
    sea.set(xlim=(0, 10), ylim=(-0.3, 5.4))
    sea.axis("off")
    x = np.linspace(0, 10, 400)
    floor = np.interp(x, [0, 0.9, 2.0, 9.0, 9.35, 9.6, 10], [4.6, 4.6, 0.6, 0.6, 4.0, 4.3, 4.3])
    floor += 0.1 * np.sin(3 * x) * ((x > 2.0) & (x < 9.0))
    sea.fill_between(x, floor, 4.0, where=floor < 4.0, color=SKY, alpha=0.18, lw=0)
    sea.fill_between(x, -0.3, floor, color=TAN, alpha=0.35, lw=0)
    sea.plot(x, floor, color=INK2, lw=0.8)
    sea.text(0.1, 3.7, "Sumatra", color=INK, fontsize=7.5, va="top")
    sea.text(9.95, 4.45, "Diego Garcia", color=INK, fontsize=7.5, ha="right", va="bottom")
    sea.plot([2.15, 2.35], [0.25, 0.25], "*", color=ORANGE, ms=9)
    sea.text(2.25, 0.0, "two quakes in one spot, years apart", color=ORANGE, fontsize=7.5, va="top", ha="left")
    sea.plot([0.75], [4.68], "v", color=INK, ms=5)
    sea.plot([0.8, 2.15], [4.55, 0.35], color=INK2, lw=0.7, ls=(0, (2, 2)))
    sea.text(0.15, 5.25, "land stations check the quakes are twins", color=INK, fontsize=7.5, va="top")
    wave = np.linspace(2.6, 8.5, 300)
    sea.plot([2.25, 2.6], [0.35, 2.5], color=BLUE, lw=1.2)
    sea.plot(wave, 2.5 + 0.12 * np.sin(9 * wave), color=BLUE, lw=1.2)
    sea.text(
        5.4,
        2.8,
        "the sound crosses the ocean,\nfaster where the water is warmer",
        color=BLUE,
        fontsize=7.5,
        ha="center",
        va="bottom",
    )
    sea.plot([8.65, 8.65], [0.6, 2.5], color=INK2, lw=0.7)
    sea.plot([8.65], [2.5], "o", color=INK, ms=5)
    sea.text(8.5, 1.9, "hydrophone\n(underwater\nmicrophone)", color=INK, fontsize=7.5, ha="right", va="top")
    sea.plot([3.6, 3.6], [1.2, 2.1], color=GREEN, lw=0.7, ls=(0, (2, 2)))
    sea.plot([3.6], [1.15], "s", color=GREEN, ms=4)
    sea.text(3.75, 1.15, "Argo float measures\ntemperature directly", color=GREEN, fontsize=7.5, va="center")
    t = np.linspace(-3, 6, 400)
    for off, shift, colour, label in ((1.4, 0.0, INK2, "quake A"), (0.0, -1.0, BLUE, "quake B, warmer ocean")):
        env = np.exp(-((t - shift - 1.2) ** 2) / 1.2) * (t > shift - 0.5)
        arr.plot(t, off + 0.5 * env * np.sin(7 * (t - shift)), color=colour, lw=0.9)
        arr.text(-3, off + 0.62, label, color=colour, fontsize=7.5, va="bottom")
        arr.plot([1.2 + shift] * 2, [off - 0.55, off + 0.55], color=colour, lw=0.6, ls=(0, (2, 2)))
    arr.annotate("", (0.2, -0.85), xytext=(1.2, -0.85), arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9})
    arr.text(0.7, -1.05, "arrives a little sooner", color=BLUE, fontsize=7.5, ha="center", va="top")
    arr.set(xlim=(-3, 6), ylim=(-1.6, 2.4), yticks=[], xticks=[])
    arr.spines[["left", "bottom"]].set_visible(False)
    arr.set_title("What the hydrophone records", color=INK)
    _save(fig, name="post_explainer")


def post() -> None:
    """Draw the post's single-panel figures into out/fig/."""
    log = open("out/argo.log").read()
    _, a_amp, a_peak = (float(x) for x in ARGO.findall(log)[0])
    s_amp, s_peak = (float(x) for x in SEISMIC.findall(log)[0])
    m = np.linspace(0, 12, 200)
    fig, ax = plt.subplots(figsize=(5.0, 2.8), constrained_layout=True)
    ax.plot(m, s_amp * np.cos(2 * np.pi * (m - s_peak) / 12), color=BLUE, lw=1.6)
    ax.plot(m, a_amp * np.cos(2 * np.pi * (m - a_peak) / 12), color=ORANGE, lw=1.6, ls="--")
    figstyle.label_at(ax, x=s_peak + 0.3, y=s_amp + 3, text="earthquake sound", colour=BLUE)
    figstyle.label_at(ax, x=0.3, y=-47, text="Argo floats, 500–1500 m", colour=ORANGE)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xticks([0.5, 3.5, 6.5, 9.5], labels=["Jan", "Apr", "Jul", "Oct"])
    ax.set(xlim=(0, 12), ylim=(-50, 50), ylabel="Path-mean temperature (mK)")
    _save(fig, name="post_cycle")
    ref = open("out/referee_argo.log").read()
    bands = [(b, float(a)) for b, a in BAND.findall(ref) if b != "500-1500"]
    amp, lo, hi = (float(x) for x in CYCLE.findall(open("out/referee_cycle.log").read())[0])
    fig, ax = plt.subplots(figsize=(4.6, 2.8), constrained_layout=True)
    ax.barh([f"{b} m" for b, _ in bands], [a for _, a in bands], color=ORANGE, height=0.55)
    ax.axvspan(lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.axvline(amp, color=BLUE, lw=1.4)
    figstyle.label_at(ax, x=amp + 1.5, y=3.3, text="earthquake sound", colour=BLUE)
    ax.invert_yaxis()
    ax.set_xlabel("Size of the yearly cycle (mK)")
    _save(fig, name="post_depth")
    rows = VARIANT.findall(open("out/referee_pairs.log").read())
    rows = [
        r for i, r in enumerate(rows) if r[1:] not in [q[1:] for q in rows[:i]]
    ]  # two outlier cuts drop the same pairs
    names = {
        "frozen fit, median over elements": "As fitted",
        "joint fit, every element a row, clusters over events": "Every hydrophone a row",
        "T CC >= 0.5": "Sound match ≥ 0.5",
        "T CC >= 0.7": "Sound match ≥ 0.7",
        "T CC >= 0.8": "Sound match ≥ 0.8",
        "both events in ComCat (own locations)": "Both quakes catalogued",
    }
    fig, ax = plt.subplots(figsize=(5.0, 3.0), constrained_layout=True)
    for i, (_name, _n, t, a, b) in enumerate(rows):
        ax.plot([float(a), float(b)], [i, i], color=BLUE if i == 0 else INK2, lw=1.4)
        ax.scatter(float(t), i, color=BLUE if i == 0 else INK2, s=22, zorder=2)
    ax.set_yticks(range(len(rows)), labels=[names.get(r[0], "Two outlying pairs removed") for r in rows], fontsize=7)
    ax.axvline(0, color=INK2, lw=0.6, ls="--")
    ax.invert_yaxis()
    ax.set_xlabel("Warming trend (mK per year), 95% interval")
    _save(fig, name="post_variants")


if __name__ == "__main__":
    figstyle.apply()
    warming()
    setting()
    post()
    explainer()
