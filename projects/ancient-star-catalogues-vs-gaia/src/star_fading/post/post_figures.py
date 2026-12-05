"""Draw the Substack post's figures for the old-catalogue search from the probe's catalogues and logs into out/fig/.

Run from the probe folder through lab.py. Ancient magnitudes come from the VizieR editions in dl/, later ones from the
logged runs in out/, and the few read by hand (al-Sufi's and Flamsteed's for ζ Eridani) from the note's table."""

import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
from probe_common import figstyle
from probe_common.figstyle import BLUE, FAINT, INK, INK2, ORANGE

from star_fading.ranking.catalogue_outliers import table

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - the backend is set first

OUT, FIG = Path("out"), Path("out/fig")
THETA, ZETA = "13847", "15197"
# catalogue label, VizieR table, magnitude column, qualifier column; None where the value comes from a log or the note
CATALOGUES = [
    ("Ptolemy\nc. 137", "ptolema", "VP", "q_VP"),
    ("al-Sufi", None, None, None),
    ("Ulugh Beg\nc. 1437", "ulughbeg", "VU", "q_VU"),
    ("Tycho\n1598", "Tycho-Brahe", "VB", None),
    ("Hevelius\n1690", "hevelius", "VH", "q_VH"),
    ("Flamsteed\n1725", None, None, None),
    ("Argelander\n1843", None, None, None),
    ("Gould\n1879", None, None, None),
    ("Pritchard\n1885", None, None, None),
    ("Hipparcos\n1997", None, None, None),
]
BRIGHT_RA = [(0.0, 3 + 47 / 60), (23 + 15 / 60, 24.0)]  # the note: 23h15m to 3h47m
QUALIFIER = {"b": -1 / 3, "f": 1 / 3}
BY_HAND = {ZETA: {"al-Sufi": 4.0, "Flamsteed\n1725": 3.0}}  # the note's table, read from Hafez and Baily by eye


def _log(*, name: str) -> str:
    return (OUT / name).read_text()


def _num(*, pattern: str, text: str) -> float:
    found = re.search(pattern, text)
    if found is None:
        raise ValueError(f"no match for {pattern!r}")
    return float(found.group(1))


def _record(*, hip: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for label, name, mag, qual in CATALOGUES:
        if name is None or mag is None:
            continue
        for r in table(name):
            if r["HIP"] == hip and r["I"] in ("1", "2") and r[mag] in "123456" and r[mag]:
                out[label] = int(r[mag]) + (QUALIFIER.get(r[qual], 0.0) if qual else 0.0)
    gould, modern = _log(name="gould.log"), _log(name="referee_modern.log")
    if hip == THETA:
        out["al-Sufi"] = _num(pattern=r"θ Eridani \(HR 897\): al-Sufi ([\d.]+)", text=_log(name="referee_sufi.log"))
        out["Gould\n1879"] = _num(pattern=r"θ Eridani \(HIP 13847\): Gould ([\d.]+)", text=gould)
        out["Hipparcos\n1997"] = _num(pattern=r"θ Eridani \(HIP 13847\): Gould [\d.]+, V ([\d.]+)", text=gould)
    else:
        out |= BY_HAND[hip]
        arg = _log(name="argelander.log")
        out["Argelander\n1843"] = _num(pattern=r"HIP 15197 \(HIP 15197\): Argelander ([\d.]+)", text=arg)
        out["Gould\n1879"] = _num(pattern=r"ζ Eridani \(HIP 15197\): Gould ([\d.]+)", text=modern)
        out["Pritchard\n1885"] = _num(pattern=r"HIP 15197: Pritchard ([\d.]+)", text=modern)
        out["Hipparcos\n1997"] = _num(pattern=r"ζ Eridani \(HIP 15197\): Gould [\d.]+, V ([\d.]+)", text=modern)
    return out


def explainer() -> None:
    """Draw how an old catalogue's eye magnitudes are set against modern ones to find a star seen too bright."""
    fig, (scale, link, odd) = plt.subplots(1, 3, figsize=(7.0, 3.2), width_ratios=[0.7, 1.2, 1.3], layout="constrained")
    for ax in (scale, link):
        ax.set_axis_off()
        ax.set_ylim(6.7, 0.3)
    scale.set_xlim(0, 1)
    scale.set_title("1. The magnitude scale", color=INK)
    for m in range(1, 7):
        scale.scatter(0.25, m, s=(7 - m) ** 2 * 9, color=INK, marker="*")
        scale.text(0.55, m, f"{m}", va="center", fontsize=8, color=INK)
    scale.annotate("", (0.85, 1), (0.85, 6), arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.8})
    scale.text(0.92, 3.5, "brighter", rotation=90, va="center", ha="left", fontsize=7.5, color=INK2)
    scale.text(0.0, 6.6, "smaller number,\nbrighter star", va="top", fontsize=7.5, color=INK2)
    link.set_xlim(-0.3, 1.45)
    link.set_title("2. Then and now", color=INK)
    for x, name in ((0.0, "Ptolemy's eye\nc. 137"), (1.0, "Hipparcos\n1997")):
        link.plot([x, x], [1, 6], color=INK2, lw=0.8)
        link.text(x, 6.55, name, ha="center", va="top", fontsize=7.5, color=INK)
    for m in range(1, 7):
        link.plot([-0.06, 0.0], [m, m], color=INK2, lw=0.8)
        link.text(-0.1, m, f"{m}", ha="right", va="center", fontsize=7.5, color=INK2)
    for old, now in ((2, 2.3), (3, 3.2), (4, 3.8), (4, 4.4), (5, 4.9), (5, 5.3), (6, 5.7)):
        link.plot([0, 1], [old, now], color=FAINT, lw=0.8)
    link.plot([0, 1], [1, 2.9], color=ORANGE, lw=1.6)
    link.scatter([0, 1], [1, 2.9], s=18, color=ORANGE, zorder=3)
    link.text(1.06, 2.9, "θ Eridani:\nfirst then,\nthird now", va="center", fontsize=7.5, color=ORANGE)
    rng = np.random.default_rng(1)
    now = rng.uniform(1.5, 6.0, 60)
    old = np.clip(np.round(now + rng.normal(0, 0.45, now.size)), 1, 6)
    odd.scatter(now, old + rng.uniform(-0.12, 0.12, now.size), s=9, color=FAINT)
    odd.plot([1.2, 6.2], [1.2, 6.2], color=INK2, lw=0.8, ls=(0, (3, 3)))
    odd.scatter([2.9], [1], s=30, color=ORANGE, zorder=3)
    arrow = {"arrowstyle": "->", "color": ORANGE, "lw": 0.8}
    tip = "seen far too bright:\na faded star,\nor chance?"
    odd.annotate(tip, (3.05, 1.0), (6.3, 0.75), fontsize=7.5, color=ORANGE, arrowprops=arrow, va="top")
    grey = {"arrowstyle": "->", "color": INK2, "lw": 0.6}
    fit = "the fit: where a\nsteady star lands"
    odd.annotate(fit, (3.3, 3.3), (2.9, 5.4), fontsize=7.5, color=INK2, arrowprops=grey, va="center")
    odd.set_xlim(6.4, 1.0)
    odd.set_ylim(6.5, 0.5)
    odd.set_xticks([])
    odd.set_yticks([])
    odd.set_xlabel("today  (brighter →)")
    odd.set_ylabel("in the old catalogue  (brighter →)")
    odd.set_title("3. Finding the odd one out", color=INK)
    fig.savefig(FIG / "how_fade_search.png")
    plt.close(fig)


def hero() -> None:
    """Draw θ and ζ Eridani's magnitude in every catalogue that lists them, Ptolemy to Hipparcos."""
    labels = [c[0] for c in CATALOGUES]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, layout="constrained")
    for ax, hip, name in ((axes[0], THETA, "θ Eridani"), (axes[1], ZETA, "ζ Eridani")):
        rec = _record(hip=hip)
        print(f"hero {name}: " + ", ".join(f"{k.split()[0]} {v:.2f}" for k, v in rec.items()))
        now = rec["Hipparcos\n1997"]
        x = [labels.index(k) for k in rec]
        ax.axhline(now, color=FAINT, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.scatter(x, list(rec.values()), s=36, color=[BLUE if k.startswith("Hip") else ORANGE for k in rec], zorder=3)
        ax.set_ylim(now + 1.0, now - 2.6)
        ax.set_ylabel("magnitude\n(brighter up)")
        ax.set_title(name, color=INK)
        figstyle.label_at(ax, x=len(labels) - 1, y=now - 0.3, text="today", colour=BLUE, ha="center")
    axes[1].set_xticks(range(len(labels)), labels, fontsize=7)
    axes[1].set_xlim(-0.5, len(labels) - 0.1)
    fig.savefig(FIG / "eridani_record.png")
    plt.close(fig)


def reach() -> None:
    """Draw the share of injected fades each search recovers, against fade size."""
    ptolemy = re.findall(r"fade ([\d.]+) mag injected.*recovered ([\d.]+)", _log(name="referee_ptolemy.log"))
    modern = _log(name="referee_modern.log")
    fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
    series = [("Ptolemy", ptolemy, ORANGE)]
    for name in ("Gould", "Argelander"):
        line = re.search(rf"^{name}: .*fade size (.*)$", modern, flags=re.M)
        if line is None:
            raise ValueError(f"no reach line for {name}")
        series.append((name, re.findall(r"([\d.]+): ([\d.]+)", line.group(1)), BLUE if name == "Gould" else INK2))
    for name, pairs, colour in series:
        mag, share = np.array([float(a) for a, _ in pairs]), np.array([float(b) for _, b in pairs])
        print(f"reach {name}: " + ", ".join(f"{a:.1f} mag {b:.0%}" for a, b in zip(mag, share, strict=True)))
        ax.plot(mag, share * 100, "o-", color=colour, ms=4)
        end = {"Ptolemy": (3.0, 89.8), "Gould": (1.0, 100.0), "Argelander": (1.0, 96.0)}[name]
        figstyle.label_at(ax, x=end[0], y=end[1] - (5 if name == "Argelander" else 0), text=name, colour=colour)
    ax.set_xlabel("fade since the catalogue (magnitudes)")
    ax.set_ylabel("share of stars where\nthe search would see it (%)")
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 105)
    fig.savefig(FIG / "fade_reach.png")
    plt.close(fig)


def counts() -> None:
    """Draw how many stars Gould and Argelander saw much brighter or much fainter than today."""
    gould, arg, modern = _log(name="gould.log"), _log(name="argelander.log"), _log(name="referee_modern.log")
    rows = [
        (
            "Gould 1879",
            _num(pattern=r"1879 by 0.5\+ mag: (\d+)", text=gould),
            _num(pattern=r"1879 by .*fainter \(mirror\): (\d+)", text=gould),
        ),
        (
            "Gould, zones corrected",
            _num(pattern=r"after zone medians: .*mag (\d+),", text=modern),
            _num(pattern=r"after zone medians: .*fainter (\d+)", text=modern),
        ),
        (
            "Argelander 1843",
            _num(pattern=r"1843 by 0.5\+ mag: (\d+)", text=arg),
            _num(pattern=r"1843 by .*fainter \(mirror\): (\d+)", text=arg),
        ),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 2.6), layout="constrained")
    y = np.arange(len(rows))[::-1]
    for k, (name, bright, faint) in enumerate(rows):
        print(f"counts {name}: brighter then {bright:.0f}, fainter then {faint:.0f}")
        ax.barh(y[k] + 0.18, bright, height=0.34, color=ORANGE)
        ax.barh(y[k] - 0.18, faint, height=0.34, color=BLUE)
        ax.text(bright + 0.5, y[k] + 0.18, f"{bright:.0f}", va="center", fontsize=7, color=INK)
        ax.text(faint + 0.5, y[k] - 0.18, f"{faint:.0f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("stars 0.5 mag or more off today's brightness")
    ax.set_xlim(0, 38)
    figstyle.label_at(ax, x=20, y=y[0] + 0.18, text="brighter then than today", colour=ORANGE)
    figstyle.label_at(ax, x=20, y=y[0] - 0.18, text="fainter then than today", colour=BLUE)
    fig.savefig(FIG / "brighter_fainter.png")
    plt.close(fig)


def zones() -> None:
    """Draw Gould's median residual in each 2-hour zone of right ascension."""
    line = re.search(r"by 2 h zone of right ascension: (.*)$", _log(name="referee_modern.log"), flags=re.M)
    if line is None:
        raise ValueError("no zone line")
    pairs = re.findall(r"(\d+)h ([-+][\d.]+)", line.group(1))
    hour, med = np.array([float(h) for h, _ in pairs]), np.array([float(m) for _, m in pairs])
    print("zones Gould: " + ", ".join(f"{h:.0f}h {m:+.2f}" for h, m in zip(hour, med, strict=True)))
    fig, ax = plt.subplots(figsize=(6.0, 3.0), layout="constrained")
    for lo, hi in BRIGHT_RA:
        ax.axvspan(lo, hi, color=FAINT, alpha=0.25, lw=0)
    figstyle.label_at(ax, x=BRIGHT_RA[0][1], y=-0.29, text="where all 12 too-bright stars lie", colour=INK2)
    ax.bar(hour + 1, med, width=1.7, color=[ORANGE if m < -0.1 else FAINT for m in med])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(0, 25, 2), [f"{h}h" for h in range(0, 25, 2)])
    ax.set_xlim(0, 24)
    ax.set_ylim(0.2, -0.32)
    ax.set_xlabel("right ascension (2-hour zones)")
    ax.set_ylabel("Gould's median offset\nfrom the fit (mag, brighter up)")
    fig.savefig(FIG / "gould_zones.png")
    plt.close(fig)


def main() -> None:
    """Draw every post figure into out/fig/ and print its numbers."""
    figstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    explainer()
    hero()
    reach()
    counts()
    zones()


if __name__ == "__main__":
    main()
