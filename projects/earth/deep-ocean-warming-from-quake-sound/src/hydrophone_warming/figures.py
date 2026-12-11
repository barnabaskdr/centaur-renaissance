"""Draw the note's figures into out/fig/. Figure 1: the Nias-box pairs' path-mean warming against the years between
events, net of the yearly cycle, with the seismic and Argo trends, and both yearly cycles. Figure 2: a map of the pairs
and the path to H08, and one pair's T waves. Run from the probe folder: python -m hydrophone_warming.figures"""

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
ARGO = re.compile(r"trend \+([\d.]+) .*annual amplitude ([\d.]+) mK, warmest month ([\d.]+)")
SEISMIC = re.compile(r"annual ([\d.]+) mK, warmest ([\d.]+)")


def warming() -> None:
    """Draw figure 1, the Nias-box path-mean warming against years between events, with both yearly cycles."""
    g = _pairs_fit(NIAS_BOX)
    r = _ols(g)
    y = g.delay.values * r["lref"] / g.dist.values
    w = 2 * np.pi
    t1, t2, b = r["t1"], r["t2"], r["beta"]
    season = b[1] * (np.sin(w * t2) - np.sin(w * t1)) + b[2] * (np.cos(w * t2) - np.cos(w * t1))
    mk = 1000 / S_PER_K
    with open("out/argo.log") as fh:
        log = fh.read()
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


if __name__ == "__main__":
    figstyle.apply()
    warming()
    setting()
