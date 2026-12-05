"""Draw the Substack post's figures for the sunquake detector tests from the probe's logged data into out/fig/.

Run from the probe folder through lab.py. The scorer mirrors detector_retune.py's picked variant, copied rather than
imported so the frozen package stays untouched. Prints each figure's numbers so the post can be checked against them."""

import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Circle, Rectangle
from probe_common import figstyle
from probe_common.figstyle import BLUE, FAINT, INK, INK2, ORANGE, SKY, YELLOW

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend is set first

OUT, FIG = Path("out"), Path("out/fig")
PX_MM = 0.03 * np.pi / 180 * 696.0  # the ratio maps' pixel, as detector_retune.py
FRAME_MIN = 0.75  # one HMI 45 s frame
SPAN = (-5, 30)  # frames after onset the picked variant scores
HERO = {
    "flare": ("004_2013-11-06T133900", "M3.8 flare, 6 November 2013"),
    "null": ("005_2013-11-08T133900", "Same spot, no flare, 8 November 2013"),
}
TESTS = [
    ("time-distance stack", "Time-distance stack\n(development rows)"),
    ("strong held-out", "Holography, held-out\nflares M4.7 and above"),
    ("weak held-out", "Holography, held-out\nflares below M4.7"),
]


def _peak_map(path: Path) -> tuple[np.ndarray, float]:
    d = np.load(path)
    snap, pre, i_fl = d["5-7"].astype(np.float32), int(d["pre"]), int(d["i_fl"])
    after = snap[max(i_fl + SPAN[0], 0) : min(i_fl + SPAN[1], len(snap))]
    peak = after.max(axis=0) / float(np.percentile(snap[:pre], 99.9))
    return peak, float(np.sort(peak.ravel())[-10:].mean())


def explainer() -> None:
    """Draw a schematic of a sunquake: the flare, the sound it drives into the Sun and the ripple SDO sees."""
    fig, (side, top) = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained", width_ratios=(2.3, 1))
    side.set(xlim=(0, 10), ylim=(-0.4, 5.6), aspect="equal")
    top.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.4), aspect="equal")
    for ax in (side, top):
        ax.axis("off")
    side.fill_between([0, 10], -0.4, 3, color=YELLOW, alpha=0.12, lw=0)
    side.plot([0, 10], [3, 3], color=INK2, lw=1)
    side.text(0.1, 2.85, "visible surface", color=INK2, fontsize=7, va="top")
    side.text(0.1, -0.25, "inside the Sun", color=INK2, fontsize=7, va="bottom")
    theta = np.linspace(0, np.pi, 60)
    side.plot(2.2 + 0.7 * np.cos(theta), 3 + 1.5 * np.sin(theta), color=ORANGE, lw=1.4)
    side.scatter([1.5, 2.9], [3, 3], s=60, color=ORANGE, marker="*", zorder=3)
    side.text(2.2, 4.65, "flare: magnetic energy\nreleased above the surface", color=ORANGE, fontsize=7.5, ha="center")
    side.annotate("", (2.9, 3.05), xytext=(3.6, 4.0), arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 0.9})
    side.text(3.7, 4.0, "energy hits\nthe surface", color=ORANGE, fontsize=7.5, va="bottom")
    for reach, alpha in ((1.4, 1.0), (2.8, 0.8), (4.4, 0.6), (6.2, 0.45)):
        x = 2.9 + reach / 2 * (1 - np.cos(theta))
        side.plot(x, 3 - 0.32 * reach * np.sin(theta), color=BLUE, lw=1, alpha=alpha)
        side.plot([2.9 + reach - 0.15, 2.9 + reach, 2.9 + reach + 0.15], [3, 3.18, 3], color=BLUE, lw=1.2, alpha=alpha)
    side.text(6.0, 0.25, "sound waves dive in and\nbend back up to the surface", color=BLUE, fontsize=7.5, ha="center")
    side.text(9.85, 3.35, "the ripple arrives\nfarther out over time", color=BLUE, fontsize=7.5, ha="right")
    side.add_patch(Rectangle((8.35, 4.85), 0.5, 0.35, color=INK2))
    side.add_patch(Rectangle((7.75, 4.95), 0.5, 0.15, color=SKY))
    side.add_patch(Rectangle((8.95, 4.95), 0.5, 0.15, color=SKY))
    side.plot([8.6, 8.6], [4.8, 4.1], color=INK2, lw=0.8, ls=(0, (2, 2)))
    side.text(8.6, 5.3, "SDO films the surface\nmoving up and down", color=INK, fontsize=7.5, ha="center", va="bottom")
    for radius, alpha in ((0.7, 1.0), (1.4, 0.8), (2.1, 0.6), (2.8, 0.45)):
        top.add_patch(Circle((0, 0), radius, fill=False, color=BLUE, lw=1.2, alpha=alpha))
    top.scatter([0], [0], s=80, color=ORANGE, marker="*", zorder=3)
    top.set_title("Seen from above", color=INK)
    top.text(
        0,
        -3.15,
        "rings spread out from the flare,\nlike ripples on a pond",
        color=BLUE,
        fontsize=7.5,
        ha="center",
        va="top",
    )
    fig.savefig(FIG / "sunquake_explainer.png")
    plt.close(fig)


def hero() -> None:
    """Draw the egression peak maps of the strongest weak held-out flare and its own quiet window, on one scale."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), layout="constrained")
    maps = {k: _peak_map(OUT / f"h1/weak/maps/{name}.npz") for k, (name, _) in HERO.items()}
    half = maps["flare"][0].shape[0] * PX_MM / 2
    im = None
    for ax, (kind, (_, title)) in zip(axes, HERO.items(), strict=True):
        peak, score = maps[kind]
        im = ax.imshow(peak, origin="lower", cmap="magma", vmin=0.0, vmax=6.5, extent=(-half, half, -half, half))
        ax.set_title(f"{title}\nscore {score:.2f}", color=BLUE if kind == "flare" else ORANGE)
        ax.set_xlabel("Mm from the flare site")
        print(f"hero {kind}: score {score:.2f}, map {peak.shape[0]} px = {2 * half:.1f} Mm across")
    axes[0].set_ylabel("Mm from the flare site")
    if im is not None:
        bar = fig.colorbar(im, ax=axes, shrink=0.85)
        bar.set_label("Peak egression power / quiet level")
    fig.savefig(FIG / "hero_egression.png")
    plt.close(fig)


def time_distance() -> None:
    """Redraw the 2017 X9.3 time-distance diagram from reproduce_2017_flare.py's td.npy."""
    td = np.load(OUT / "td.npy")
    t = (np.arange(td.shape[0]) - 13) * FRAME_MIN  # minutes from 11:55 TAI, as time_distance_plot.py
    fig, ax = plt.subplots(figsize=(7.0, 3.4), layout="constrained")
    ax.imshow(
        np.clip(td, -60, 60).T,
        aspect="auto",
        origin="lower",
        cmap="gray",
        extent=(float(t[0]), float(t[-1]), 0.0, td.shape[1] * 0.36),
    )
    ax.set_xlabel("Minutes after 11:55 UT (TAI), 6 September 2017")
    ax.set_ylabel("Distance from the flare (Mm)")
    ax.set_title("The 2017 X9.3 flare in raw Doppler data: the flare's own signal swamps any ripple")
    print(f"time-distance: {td.shape[0]} frames, {td.shape[1]} rings, {t[0]:.1f} to {t[-1]:.1f} min")
    fig.savefig(FIG / "x93_time_distance.png")
    plt.close(fig)


def variants() -> None:
    """Draw the 144 retune variants: flares above the highest null against AUC, with the pick marked."""
    rows = [
        (int(a), float(b))
        for a, b in re.findall(r"^\s*(\d+) (0\.\d+) ", (OUT / "h1/dev2/retune.log").read_text(), flags=re.M)
    ]
    n, auc = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    jitter = np.random.default_rng(seed=1).uniform(-0.18, 0.18, len(n))
    fig, ax = plt.subplots(figsize=(7.0, 3.4), layout="constrained")
    ax.scatter(n[1:] + jitter[1:], auc[1:], s=10, color=FAINT)
    ax.scatter([n[0]], [auc[0]], s=40, color=ORANGE, zorder=3)
    ax.annotate(
        f"picked: {n[0]} of 21, AUC {auc[0]:.2f}",
        (float(n[0]), float(auc[0])),
        xytext=(4, -14),
        textcoords="offset points",
        color=ORANGE,
        fontsize=7.5,
    )
    ax.axvline(0.8 * 21, color=INK2, lw=0.7, ls=(0, (3, 3)))
    ax.text(0.8 * 21 - 0.2, float(auc.min()), "80% of 21", color=INK2, fontsize=7, ha="right", va="bottom")
    ax.set_xlim(-0.5, 19)
    ax.set_xticks(range(0, 19, 2))
    ax.set_xlabel("Development flares above the highest quiet window (of 21)")
    ax.set_ylabel("AUC (flare beats null)")
    ax.set_title("144 detector variants tried on the same 41 development windows")
    print(f"variants: {len(rows)}, best {n[0]} of 21 at AUC {auc[0]:.3f}, max recovered {n.max()}")
    fig.savefig(FIG / "variant_search.png")
    plt.close(fig)


def tests() -> None:
    """Draw recovery and false-alarm rates with their 95% intervals for each test against the frozen pass line."""
    text = (OUT / "referee_power.log").read_text()
    pat = r"^{}, {}: (\d+) of (\d+) = \d+% \(95% (\d+)%-(\d+)%\)"
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), layout="constrained", sharey=True)
    for ax, side, line, colour, title in (
        (axes[0], "flares", 80, BLUE, "Flares detected (pass needs 80%)"),
        (axes[1], "nulls", 5, ORANGE, "Quiet windows firing (pass needs under 5%)"),
    ):
        for y, (key, _) in enumerate(TESTS):
            m = re.search(pat.format(re.escape(key), side), text, flags=re.M)
            if m is None:
                raise SystemExit(f"no {key} {side} line in referee_power.log")
            k, n, lo, hi = (int(g) for g in m.groups())
            ax.plot([lo, hi], [-y, -y], color=colour, lw=2.5, solid_capstyle="butt", alpha=0.45)
            ax.plot([100 * k / n], [-y], "o", color=colour, ms=6)
            x = max(hi, line) + 2 if hi < line < hi + 12 else hi + 2  # keep the label off the pass line
            ax.text(x, -y, f"{k} of {n}", color=colour, fontsize=7.5, va="center")
            print(f"tests: {key} {side} {k} of {n}, 95% {lo}-{hi}%")
        ax.axvline(line, color=INK, lw=0.8, ls=(0, (3, 3)))
        ax.set_xlim(-3, 113)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Per cent (bar: 95% interval)")
        ax.set_title(title)
    axes[0].set_yticks([-y for y in range(len(TESTS))], [label for _, label in TESTS])
    axes[0].set_ylim(-len(TESTS) + 0.5, 0.6)
    fig.savefig(FIG / "test_results.png")
    plt.close(fig)


def main() -> None:
    """Draw every post figure into out/fig/."""
    figstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    for draw in (explainer, hero, time_distance, variants, tests):
        draw()
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()
