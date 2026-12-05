"""Draw the Substack post's figures for the Hungarian press fireball catalogue from the probe's logged data.

Run from the probe folder through lab.py. The random-bearing null is redrawn with cold_read_checks.py's seed and order,
so its printed counts must match out/referee_null.log. Prints each figure's numbers so the post can be checked."""

import csv
import math
import re
from datetime import date
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge
from probe_common import figstyle
from probe_common.figstyle import BLUE, FAINT, INK, INK2, ORANGE, YELLOW

from press_fireballs.cold_read_checks import CHECKS, DRAWS, NYIRABRANY, ROSE, SEED, _best, _grid
from press_fireballs.triangulate_paths import POINTS, _xy

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend is set first

OUT, FIG = Path("out"), Path("out/fig")
PREDICTED = {"1870s": (15, 35), "1880s": (6, 9), "1890s": (15, 25), "1900s": (25, 50), "1910s": (15, 40),
             "1920s": (20, 45), "1930s": (15, 30)}  # paper Table 1; the 1880s range is the wide query's  # fmt: skip
# paper section 3.2: Meteoritical Bulletin falls on the pre-1920 kingdom's territory, 1870-1939, and whether the
# press reports them; Hajdúsámson is the press-only stone the database lacks
FALLS = [("Zsadány", 1875, "yes"), ("Mócs", 1882, "yes"), ("Nagy-Borové", 1895, "yes"), ("Ófehértó", 1900, "yes"),
         ("Kis-Győr (doubtful)", 1901, "yes"), ("Minnichhof", 1905, "yes"), ("Kisvarsány", 1914, "yes"),
         ("Nyírábrány", 1914, "no"), ("Tauti", 1937, "no"), ("Hajdúsámson", 1921, "press")]  # fmt: skip
LIFT = {"Ófehértó": -14, "Kis-Győr (doubtful)": 20}  # label offsets in points where years crowd
TABLE = re.compile(r"^(\d{4}s): primary (\d+), journal only (\d+), .*per 100k azonban ([\d.]+)")
KISVARSANY = re.compile(r"Kisvarsány geocoded at ([\d.]+)N ([\d.]+)E")


def hero() -> None:
    """Draw every catalogued fireball by year and day of year, journal-only events in orange."""
    rows = list(csv.DictReader((OUT / "catalogue_s1.tsv").open(encoding="utf-8"), delimiter="\t"))
    pts: dict[str, list[tuple[float, float]]] = {"no": [], "yes": [], "month": []}
    for r in rows:
        y, m = int(r["date"][:4]), int(r["date"][5:7])
        day = re.match(r"\d{4}-\d{2}-(\d{2})", r["date"])
        doy = date(y, m, int(day.group(1)) if day else 15).timetuple().tm_yday
        pts["month" if day is None else r["journal_only"]].append((y + doy / 366, float(doy)))
    fig, ax = plt.subplots(figsize=(8.0, 3.6), layout="constrained")
    for key, colour, marker in (("no", BLUE, "o"), ("yes", ORANGE, "o"), ("month", INK2, "_")):
        xs, ys = [p[0] for p in pts[key]], [p[1] for p in pts[key]]
        ax.scatter(xs, ys, s=16 if marker == "o" else 30, marker=marker, color=colour, alpha=0.85, lw=1.0)
        print(f"hero: {len(xs)} events of kind {key}")
    starts = [date(2001, m, 1).timetuple().tm_yday for m in range(1, 13)]
    ax.set_yticks(starts, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylim(367, 0)
    ax.set_xlim(1869.5, 1940.5)
    ax.set_xticks(range(1870, 1941, 10))
    for x, text, colour in ((0.62, "● in the press", BLUE), (0.78, "● in a journal only", ORANGE),
                            (1.0, "– month only", INK2)):  # fmt: skip
        ax.text(x, 1.02, text, color=colour, fontsize=7.5, ha="right", va="bottom", transform=ax.transAxes)
    aug = sum(1 for r in rows if r["date"][5:7] == "08")
    print(f"hero: {len(rows)} events, {aug} in August")
    ax.set_ylabel("Day of the year")
    ax.set_title(f"{len(rows)} fireballs over present-day Hungary, 1870–1939")
    fig.savefig(FIG / "post_catalogue.png")
    plt.close(fig)


def _house(ax: Axes, *, x: float, y: float, size: float) -> None:
    ax.add_patch(
        Polygon(
            [(x - size, y), (x - size, y + size), (x, y + 1.7 * size), (x + size, y + size), (x + size, y)],
            closed=True,
            color=INK2,
            lw=0,
        )
    )


def _scene(ax: Axes) -> None:
    ax.add_patch(Rectangle((0, 0), 10, 0.6, color=FAINT, alpha=0.5, lw=0))
    head, tail = np.array([6.4, 2.9]), np.array([0.8, 5.7])
    side = np.array([tail[1] - head[1], head[0] - tail[0]]) / math.dist(head, tail) * 0.13
    ax.add_patch(
        Polygon([tuple(tail), tuple(head + side), tuple(head - side)], closed=True, color=ORANGE, alpha=0.8, lw=0)
    )
    ax.add_patch(Circle(tuple(head), 0.32, color=YELLOW, alpha=0.9, lw=0))
    ax.text(
        1.0,
        6.1,
        "A fireball: a grain or stone from space,\nburning bright enough to light the ground",
        fontsize=8,
        color=INK,
        va="bottom",
    )
    ax.annotate(
        "It vanishes here:\nthe end point",
        tuple(head),
        xytext=(7.0, 4.4),
        fontsize=8,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6},
    )
    ax.add_patch(
        FancyArrowPatch(
            tuple(head),
            (7.6, 0.75),
            connectionstyle="arc3,rad=-0.25",
            arrowstyle="-|>",
            mutation_scale=8,
            color=INK2,
            lw=0.9,
            linestyle=(0, (2, 2)),
        )
    )
    ax.add_patch(Circle((7.7, 0.75), 0.16, color=INK, lw=0))
    ax.text(7.2, 1.25, "A stone that survives\nlands as a meteorite", fontsize=8, color=INK, ha="right")
    _house(ax, x=2.0, y=0.6, size=0.28)
    ax.plot([2.0, head[0]], [1.2, head[1]], color=BLUE, lw=0.9, ls=(0, (3, 2)))
    ax.text(
        0.2,
        2.2,
        "A witness writes\nto the local paper:\n\u201cit vanished to\nthe north-east\u201d",
        fontsize=8,
        color=BLUE,
        va="bottom",
    )
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.set_aspect("equal")
    ax.set_title("1  What a witness sees")


def _sectors(ax: Axes) -> None:
    end = (5.0, 4.6)
    towns = (("north-east", 1.6, 1.2, 45), ("north", 5.0, 0.6, 0), ("west", 9.2, 4.6, 270))
    for word, x, y, bearing in towns:
        ax.add_patch(Wedge((x, y), 9, 90 - bearing - 22.5, 90 - bearing + 22.5, color=BLUE, alpha=0.18, lw=0))
        _house(ax, x=x, y=y - 0.2, size=0.25)
        ax.text(x, y - 0.45, f"\u201c{word}\u201d", fontsize=8, color=BLUE, ha="center", va="top")
    ax.plot(*end, marker="*", ms=13, color=ORANGE)
    ax.text(
        end[0],
        end[1] + 0.5,
        "Where the sectors meet:\nthe likely end point",
        fontsize=8,
        color=ORANGE,
        ha="center",
        va="bottom",
    )
    ax.annotate(
        "N",
        (0.6, 6.6),
        xytext=(0.6, 5.6),
        fontsize=8,
        color=INK2,
        ha="center",
        arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 0.8},
    )
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, 7.2)
    ax.set_aspect("equal")
    ax.set_title("2  Map: each town\u2019s direction becomes a 45\u00b0 sector")


def _pipeline(ax: Axes) -> None:
    steps = (
        "A reader\u2019s letter\nin a local paper",
        "Scanned into the\nArcanum archive;\nsoftware reads the text",
        "Searched for words\nsuch as t\u0171zg\u00f6mb\n(\u201cfireball\u201d)",
        "Each hit read: a storm\nor thunder means\nball lightning, dropped",
        "A catalogue row:\ndate, town and\nvanishing direction",
    )
    width, gap = 1.72, 0.35
    for i, text in enumerate(steps):
        x = i * (width + gap)
        last = i == len(steps) - 1
        ax.add_patch(
            FancyBboxPatch(
                (x, 0),
                width,
                1.0,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc=ORANGE if last else "white",
                ec=ORANGE if last else INK2,
                lw=0.8,
                alpha=0.15 if last else 1,
            )
        )
        ax.text(x + width / 2, 0.5, text, fontsize=8, color=INK, ha="center", va="center")
        if not last:
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.03, 0.5),
                    (x + width + gap - 0.03, 0.5),
                    arrowstyle="-|>",
                    mutation_scale=9,
                    color=INK2,
                    lw=0.9,
                )
            )
    ax.set_xlim(-0.05, len(steps) * (width + gap) - gap + 0.05)
    ax.set_ylim(-0.1, 1.1)
    ax.set_title("3  How a newspaper archive becomes a catalogue")


def explainer() -> None:
    """Draw the lay explainer: what a fireball is, how witnesses' directions locate its end, how the press is read."""
    fig = plt.figure(figsize=(8.0, 4.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(3.4, 1))
    scene, sectors, pipe = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    _scene(scene)
    _sectors(sectors)
    _pipeline(pipe)
    for ax in (scene, sectors, pipe):
        ax.set_axis_off()
    fig.savefig(FIG / "post_explainer.png")
    plt.close(fig)


def decades() -> None:
    """Draw each decade's events against its predicted range, and events per 100,000 'azonban' hits."""
    got = [m.groups() for ln in (OUT / "referee_table.log").read_text().splitlines() if (m := TABLE.match(ln))]
    names = [g[0] for g in got]
    total, jonly, rate = (np.array([float(g[i]) for g in got]) for i in (1, 2, 3))
    x = np.arange(len(names))
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.0, 3.2), layout="constrained", width_ratios=(3, 2))
    a.bar(x, total - jonly, color=BLUE, width=0.6)
    a.bar(x, jonly, bottom=total - jonly, color=ORANGE, width=0.6)
    for xi, n in zip(x, names, strict=True):
        lo, hi = PREDICTED[n]
        a.plot([xi + 0.36, xi + 0.36], [lo, hi], color=INK, lw=2.2, solid_capstyle="butt")
    figstyle.label_at(a, x=6.4, y=22, text="predicted\nrange", colour=INK)
    a.text(2, 48, "journal only", color=ORANGE, fontsize=7.5, ha="center")
    a.text(2, 20, "in the\npress", color="white", fontsize=7.5, ha="center")
    a.set_xticks(x, names)
    a.set_xlim(-0.6, 7.3)
    a.set_ylim(0, 60)
    a.set_ylabel("Fireballs")
    a.set_title("Fireballs found per decade")
    b.bar(x, rate, color=INK2, width=0.6)
    b.bar(x[names.index("1920s")], rate[names.index("1920s")], color=ORANGE, width=0.6)
    b.set_xticks(x, [n[2:] for n in names])
    b.set_ylabel("Per 100,000 hits for 'azonban'")
    b.set_title("Scaled by the size of the archive")
    for n, t, j, r in zip(names, total, jonly, rate, strict=True):
        print(f"decade {n}: {t:.0f} events, {j:.0f} journal only, {r:.2f} per 100k azonban, predicted {PREDICTED[n]}")
    fig.savefig(FIG / "post_decades.png")
    plt.close(fig)


def falls() -> None:
    """Draw the catalogued falls of 1870-1939 on a timeline, marked by whether the press reported them."""
    fig, ax = plt.subplots(figsize=(8.0, 2.6), layout="constrained")
    style = {"yes": (BLUE, "o", "in the press"), "no": (INK2, "x", "not found in the press"),
             "press": (ORANGE, "D", "press only, not in the database")}  # fmt: skip
    rows = {"yes": 2, "no": 1, "press": 0}
    for name, year, kind in FALLS:
        colour, marker, _ = style[kind]
        ax.scatter([year], [rows[kind]], s=40, marker=marker, color=colour, lw=1.4)
        ax.annotate(name, (year, rows[kind]), xytext=(0, LIFT.get(name, 8)), textcoords="offset points", ha="center",
                    fontsize=7, color=INK)  # fmt: skip
        print(f"fall: {name} {year} {kind}")
    ax.set_yticks(list(rows.values()), [style[k][2] for k in rows])
    for lab, k in zip(ax.get_yticklabels(), rows, strict=True):
        lab.set_color(style[k][0])
    ax.set_ylim(-0.5, 2.9)
    ax.set_xlim(1866, 1943)
    ax.set_xticks(range(1870, 1941, 10))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Meteorite falls of 1870–1939 on the old kingdom's land, against the press")
    fig.savefig(FIG / "post_falls.png")
    plt.close(fig)


def null() -> None:
    """Redraw cold_read_checks.py's random-bearing null and plot each check's distances against the observed one."""
    where = {r["station"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(
        (OUT / "fireball_stations.tsv").open(encoding="utf-8"), delimiter="\t") if r["lat"]}  # fmt: skip
    m = KISVARSANY.search((OUT / "referee_null.log").read_text())
    if m is None:
        raise SystemExit("out/referee_null.log holds no Kisvarsány position")
    refs = {"Kisvarsány": (float(m.group(1)), float(m.group(2))), "Orosháza": where["Orosháza"],
            "Nyírábrány": NYIRABRANY}  # fmt: skip
    codes = list(csv.DictReader((OUT / "fireball_triangulation_codes.tsv").open(encoding="utf-8"), delimiter="\t"))
    grid, rng = _grid(), np.random.default_rng(SEED)
    panels = []
    for event, name in CHECKS.items():  # every event draws in turn, so the generator's stream matches the log
        rows = [r for r in codes if r["event"] == event and r["vanish"] and r["station"] in where]
        origin = where[rows[0]["station"]]
        sts = [_xy(origin, p=where[r["station"]]) for r in rows]
        sound = [_xy(origin, p=where[r["station"]]) for r in codes
                 if r["event"] == event and r["detonation"] == "yes" and r["station"] in where]  # fmt: skip
        got = _best(sts, bearings=[POINTS[r["vanish"]] for r in rows], sound=sound, grid=grid)
        ends = []
        for _ in range(DRAWS):
            draw = _best(sts, bearings=list(rng.choice(ROSE, len(sts))), sound=sound, grid=grid)
            if draw and draw[1]:
                ends.append(draw[0])
        if name is None or got is None:
            print(f"null {event}: {len(ends)} of {DRAWS} draws pass")
            continue
        ref = _xy(origin, p=refs[name])
        obs = math.dist(got[0], ref)
        d = np.array([math.dist(e, ref) for e in ends])
        share = float(np.mean(d <= obs))
        print(f"null {event} to {name}: observed {obs:.0f} km, {len(d)} of {DRAWS} draws pass, share as close "
              f"{share:.3f}, median {float(np.median(d)):.0f} km")  # fmt: skip
        panels.append((event, name, obs, d, share))
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.8), layout="constrained", sharey=False)
    for ax, (event, name, obs, d, share) in zip(axes, panels, strict=True):
        ax.hist(d, bins=np.arange(0, 170, 10), color=FAINT)
        ax.axvline(obs, color=ORANGE, lw=1.6)
        ax.text(0.98, 0.95, f"press: {obs:.0f} km\n{share:.0%} of random\nas close",
                color=ORANGE, fontsize=7, ha="right", va="top", transform=ax.transAxes)  # fmt: skip
        ax.set_xlim(0, 160)
        ax.set_title(f"{event} to {name}")
        ax.set_xlabel("End point to check position (km)")
    axes[0].set_ylabel("Random-bearing draws")
    fig.savefig(FIG / "post_null.png")
    plt.close(fig)


def main() -> None:
    """Draw every post figure into out/fig/."""
    figstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    for draw in (hero, explainer, decades, falls, null):
        draw()
        print(f"drew {draw.__name__}")


if __name__ == "__main__":
    main()
