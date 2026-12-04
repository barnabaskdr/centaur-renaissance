"""Draw note.md's figure for 6733428488637673984 from logs: SkyMapper images, the 2017 occultation, WISE.

Usage: note_figure.py RESULTS_DIR OUT_PNG   (RESULTS_DIR is results/search-2026-10)"""

import csv
import io
import statistics as st
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from astropy.visualization import ZScaleInterval
from probe_common import figstyle
from probe_common.containers import members
from probe_common.figstyle import BLUE, FAINT, INK2, ORANGE, PINK

from neowise_collisions.archives_2017.skymapper_cutouts import DEC, RA, cutout
from neowise_collisions.vetting.light_curve_review import ok, visits

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend is set first

SID = "6733428488637673984"
MJD_GAIA = 55197.0  # Gaia obs_time is BJD(TCB) - 2455197.5
WINDOW = (57790.0, 57980.0)
QUIET = (56900.0, 57700.0)  # Gaia's 2014-2016 transits set the star's level, as gaia_epoch_photometry_2017.py
PRE = (57700.0, 57830.0)  # ASAS-SN's per-camera level, as asassn_sky_patrol.py
JAN0 = 57754.0  # MJD of 2017 January 0, so day numbers count from 1 January
FADE = 57840.4  # mid-point of the one-day NEOWISE fade
SPHEREX_W2 = (61120.0, 10.884, 0.033)  # wise_calibrated_excess.py's 2025-26 reading through CatWISE comparisons
ECLIPSE = (57845.0, 57915.0)  # ATLAS o points 20 days past its end set the normal level
FRAMES = {"before": "2016 Mar 26", "inside": "2017 May 25", "after": "2017 Aug 9"}  # SkyMapper i band, 100 s each


def _optical(res: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    g = list(csv.DictReader((res / f"gaia-dr4-2026-12-02/gaia_dr4_epoch_{SID}.csv").open()))
    g = [(float(r["g_obs_time"]) + MJD_GAIA, float(r["g_flux"])) for r in g if r["g_flux"] and r["g_obs_time"]]
    level = st.median(f for t, f in g if QUIET[0] < t < QUIET[1])
    out["Gaia G"] = (np.array([t for t, _ in g]), np.array([f / level for _, f in g]))
    text = (res / f"asassn-v3-2026-12-02/asassn_v3_{SID}.csv").read_text().splitlines()
    v = list(csv.DictReader(x for x in text if not x.startswith("#")))
    t_all, f_all = [], []
    for cam in sorted({r["camera"] for r in v if r["band"] == "V"}):
        c = [(float(r["bjd"]) - 2400000.5, float(r["flux"]), r["detected"] == "1") for r in v if r["camera"] == cam]
        pre = [f for t, f, d in c if PRE[0] < t < PRE[1] and d]
        if len(pre) < 5:
            continue
        t_all += [t for t, _, _ in c]
        f_all += [f / st.median(pre) for _, f, _ in c]
    out["ASAS-SN V"] = (np.array(t_all), np.array(f_all))
    return out


def _atlas(res: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = [x.split() for x in (res / f"vet-2026-11-11/atlas_2017_{SID}.txt").read_text().splitlines()[1:]]
    t, f, e = (np.array([float(r[i]) for r in rows]) for i in (0, 3, 4))
    o = np.array([r[5] == "o" for r in rows])
    after = o & (t > ECLIPSE[1] + 20)
    normal = float(np.average(f[after], weights=e[after] ** -2))
    print(f"ATLAS: o normal {normal:.0f} µJy from {after.sum()} points after the eclipse")
    return t[o], f[o] / normal


def _wise(res: Path) -> list[tuple[float, float, float, int]]:
    rows = []
    for _, blob in members(res / "vet-2026-11-11/flagged_irsa", "flagged_*.csv"):
        rows += [r for r in csv.DictReader(io.StringIO(blob.decode())) if r["sid"] == SID and ok(r)]
    return visits(rows)


def _ticks(ax: plt.Axes, *, x: float, y: float) -> None:
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # four ticks with a gap, so the star itself stays visible
        ax.plot([x + 7 * dx, x + 15 * dx], [y + 7 * dy, y + 15 * dy], color=ORANGE, lw=1.4, solid_capstyle="butt")


def main() -> None:
    """Draw the figure and print the numbers it shows."""
    res, png = Path(sys.argv[1]), Path(sys.argv[2])
    opt = _optical(res)
    vis = _wise(res)
    figstyle.apply()
    fig = plt.figure(figsize=(7.0, 7.6), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.2, 1.2])
    for i, (name, date) in enumerate(FRAMES.items()):
        img, wcs, _ = cutout(res / "skymapper-2026-12-02", name=name)
        x, y = wcs.world_to_pixel_values(RA, DEC)
        lo, hi = ZScaleInterval().get_limits(img)
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(img, origin="lower", cmap="gray_r", vmin=lo, vmax=hi)
        _ticks(ax, x=x, y=y)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(FAINT)
        ax.set_title(f"({'abc'[i]}) {date}{' (in eclipse)' if name == 'inside' else ''}")
    a, b = fig.add_subplot(grid[1, :]), fig.add_subplot(grid[2, :])
    ta, fa = opt["ASAS-SN V"]
    m = (ta > WINDOW[0]) & (ta < WINDOW[1])
    a.scatter((ta[m] - JAN0), fa[m], s=7, color=FAINT, zorder=2)
    print(f"ASAS-SN V: {m.sum()} points in MJD {WINDOW[0]:.0f}-{WINDOW[1]:.0f}")
    tg, fg = opt["Gaia G"]
    g = (tg > WINDOW[0]) & (tg < WINDOW[1])
    a.scatter((tg[g] - JAN0), fg[g], s=26, marker="D", color=BLUE, zorder=3)
    print(f"Gaia G: {g.sum()} points in MJD {WINDOW[0]:.0f}-{WINDOW[1]:.0f}")
    to, fo = _atlas(res)
    k = (to > WINDOW[0]) & (to < WINDOW[1])
    a.scatter((to[k] - JAN0), fo[k], s=12, marker="s", color=ORANGE, zorder=3)
    figstyle.label_at(a, x=float(to[k][-1] - JAN0) - 4, y=1.16, text="ATLAS o", colour=ORANGE, ha="right")
    a.axvline((FADE - JAN0), color=INK2, lw=0.7, ls=(0, (3, 3)), zorder=1)
    a.text((FADE - JAN0) + 2, 0.5, "NEOWISE\nfade", color=INK2, fontsize=7, va="center")
    figstyle.label_at(a, x=(WINDOW[0] - JAN0) + 2, y=0.8, text="ASAS-SN V", colour=INK2)
    k = int(np.argmin(fg[g]))
    figstyle.label_at(a, x=float(tg[g][k] - JAN0), y=float(fg[g][k]) + 0.12, text="Gaia G", colour=BLUE)
    months = [(32, "Feb"), (60, "Mar"), (91, "Apr"), (121, "May"), (152, "Jun"), (182, "Jul"), (213, "Aug")]
    a.set_xticks([d for d, _ in months], [n for _, n in months])
    a.set_xlim((WINDOW[0] - JAN0), (WINDOW[1] - JAN0))
    a.set_ylim(-0.15, 1.3)
    a.set_xlabel("2017")
    a.set_ylabel("Optical flux / normal")
    a.set_title("(d) Optical brightness through the 2017 eclipse")
    t = np.array([x[0] for x in vis])
    yr = 1858.88 + t / 365.25
    w1, w2 = [x[1] for x in vis], [x[2] for x in vis]
    b.plot(yr, w1, "o", color=BLUE, ms=4)
    b.plot(yr, w2, "s", color=ORANGE, ms=4)
    figstyle.label_at(b, x=yr[0], y=w1[0] + 0.12, text="W1, 3.4 µm", colour=BLUE, ha="center")
    figstyle.label_at(b, x=yr[0], y=w2[0] - 0.14, text="W2, 4.6 µm", colour=ORANGE, ha="center")
    sx = 1858.88 + SPHEREX_W2[0] / 365.25
    b.errorbar([sx], [SPHEREX_W2[1]], yerr=[SPHEREX_W2[2]], fmt="*", color=PINK, ms=9)
    figstyle.label_at(b, x=sx, y=SPHEREX_W2[1] - 0.2, text="SPHEREx\n4.6 µm", colour=PINK, ha="center")
    b.axvspan(1858.88 + 57835 / 365.25, 1858.88 + 57925 / 365.25, color=FAINT, alpha=0.35, lw=0, zorder=0)
    b.text(1858.88 + 57880 / 365.25, 12.85, "eclipse", color=INK2, fontsize=7, ha="center")
    b.invert_yaxis()
    b.set_ylim(13.0, 10.45)
    b.set_xlim(2013.8, 2026.8)
    b.set_xlabel("Year")
    b.set_ylabel("Infrared brightness (Vega mag)")
    b.set_title("(e) Infrared before and after: NEOWISE visit medians and SPHEREx")
    for v in vis:
        print(f"NEOWISE visit MJD {v[0]:.2f}: W1 {v[1]:.3f} W2 {v[2]:.3f} ({v[3]} exposures)")
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
