"""Draw the note's and post's research figures into out/fig/ from the transcription, the round logs under out/ and
the dossier page. Figure 1 recomputes the doublet null, 2 to 5 replot logged rounds, 6 counts dossier tests, 7 draws
page 48's square. Writes out/fig/ and prints what it plots. Usage: lab.py run cicada-liber-primus liber_primus.figures
"""

import random
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from probe_common import figstyle

from liber_primus.core.gematria import RESULTS, UNSOLVED, segments
from liber_primus.statistics.prime_numerology import solved_sentence_primes as t3

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "out" / "fig"
LOGS = RESULTS
DOSSIER = HERE / "dossier.html"
SHUFFLES = 1000
LAGS = range(1, 61)
RED, BLUE, GREY = figstyle.ORANGE, figstyle.BLUE, figstyle.INK2
figstyle.apply()


def _matches(stream: list[int], *, lag: int) -> int:
    return sum(a == b for a, b in zip(stream, stream[lag:], strict=False))


def _log(name: str) -> str:
    return (LOGS / name).read_text(encoding="utf-8")


def _save(fig: plt.Figure, *, name: str) -> None:
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def doublets() -> None:
    """Figure 1: doublets against shuffled runes, and the coincidence excess at each distance."""
    segs = segments()
    streams = [[c for w in segs[i][0] for c in w] for i in UNSOLVED]
    observed = sum(_matches(stream=s, lag=1) for s in streams)
    rng = random.Random(3301)
    null = []
    for _ in range(SHUFFLES):
        total = 0
        for s in streams:
            t = s[:]
            rng.shuffle(t)
            total += _matches(stream=t, lag=1)
        null.append(total)
    zs = []
    for lag in LAGS:
        obs = exp = var = 0.0
        for s in (s for s in streams if len(s) > 50):  # the lag scan's segment filter
            n = len(s) - lag
            p = sum(c * (c - 1) for c in Counter(s).values()) / (len(s) * (len(s) - 1))  # drawn without replacement
            obs += _matches(stream=s, lag=lag)
            exp += n * p
            var += n * p * (1 - p)
        zs.append((obs - exp) / var**0.5)
    print(
        f"📊 fig1: runes {sum(map(len, streams))}, doublets {observed}, shuffle mean {sum(null) / SHUFFLES:.1f}, "
        f"min {min(null)}, lag-1 z {zs[0]:.1f}, lags 2-60 z mean {np.mean(zs[1:]):+.2f}"
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True)
    a.hist(null, bins=30, color=GREY)
    a.axvline(observed, color=RED, lw=2)
    a.annotate(
        f"unsolved pages: {observed}",
        (observed, a.get_ylim()[1] * 0.9),
        xytext=(8, 0),
        textcoords="offset points",
        color=RED,
    )
    a.text(min(null) - 10, a.get_ylim()[1] * 0.5, "shuffles", ha="right", va="center", color=GREY)
    a.set_xlim(0, max(null) * 1.08)
    a.set_xlabel("doubled runes (same rune twice in a row)")
    a.set_ylabel(f"shuffled copies (of {SHUFFLES})")
    a.set_title("a  Doublets against shuffled runes", loc="left")
    b.axhline(0, color=GREY, lw=0.8)
    b.bar(list(LAGS), zs, color=[RED] + [BLUE] * (len(zs) - 1), width=0.8)
    b.set_xlabel("distance between runes (lag)")
    b.set_ylabel("equal runes against chance (sd)")
    b.set_title("b  Coincidence by distance", loc="left")
    _save(fig=fig, name="fig1_doublets.png")


def prime_units() -> None:
    """Figure 2: the solved text's prime share by unit against reshuffled units (round #529)."""
    rows = re.findall(
        r"^(\w+): prime share ([\d.]+), shuffled ([\d.]+), p ([\d.]+)$",
        _log("statistics/r529_units_real_2026-11-08.out"),
        re.M,
    )
    names = [r[0] for r in rows]
    real, null = [float(r[1]) for r in rows], [float(r[2]) for r in rows]
    print(f"📊 fig2: {dict(zip(names, real, strict=True))} against {dict(zip(names, null, strict=True))}")
    fig, ax = plt.subplots(figsize=(5.5, 3.2), constrained_layout=True)
    x = np.arange(len(names))
    ax.bar(x - 0.2, real, 0.4, color=RED)
    ax.bar(x + 0.2, null, 0.4, color=GREY)
    ax.set_xticks(x, names)
    ax.set_ylabel("share summing to a prime")
    top = max(real + null)
    ax.set_ylim(0, top * 1.25)
    figstyle.label_at(ax, x=-0.4, y=top * 1.17, text="solved pages", colour=RED)
    figstyle.label_at(ax, x=-0.4, y=top * 1.08, text="same runes, units reshuffled", colour=GREY)
    _save(fig=fig, name="fig2_prime_units.png")


def closeness() -> None:
    """Figure 4: score against the share of key correct, with each search family's real and null maxima (#019)."""
    text = _log("keysearch/x1_closeness_2026-10-30.out")
    curve = [
        (float(f), float(s), float(sd))
        for f, s, sd in re.findall(r"^   f ([\d.]+): score (-[\d.]+) \(sd ([\d.]+)\); plaintext", text, re.M)
    ]
    # A run over every segment, solved ones included, is no unsolved-page search, so it is left out.
    fams = [
        (float(r), float(n))
        for r, n, src in re.findall(r"real (-[\d.]+) \(f [\d.]+\), null (-[\d.]+) \(f [\d.]+\) \| (\S+)", text)
        if "allsegments" not in src
    ]
    print(
        f"📊 fig4: curve {len(curve)} points, {len(fams)} search families, "
        f"largest real-minus-null gap {max(r - n for r, n in fams):+.3f}"
    )
    f, s, sd = (np.array(c) for c in zip(*curve, strict=True))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True)
    a.fill_between(f * 100, s - sd, s + sd, color=BLUE, alpha=0.2)
    a.plot(f * 100, s, color=BLUE, marker="o", ms=3)
    a.set_xlabel("share of key runes correct (%)")
    a.set_ylabel("trigram score (bits per rune)")
    a.set_title("a  How a partly right key scores", loc="left")
    real, null = (np.array(c) for c in zip(*fams, strict=True))
    lo, hi = min(real.min(), null.min()) - 0.02, max(real.max(), null.max()) + 0.02
    b.plot([lo, hi], [lo, hi], color=GREY, lw=0.8)
    figstyle.label_at(ax=b, x=hi, y=hi, text="equal", colour=GREY, ha="right")
    b.scatter(null, real, s=12, color=RED)
    b.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
    b.set_xlabel("best on scrambled text (bits per rune)")
    b.set_ylabel("best on unsolved pages")
    b.set_title(f"b  {len(fams)} search families", loc="left")
    _save(fig=fig, name="fig4_closeness.png")


def power() -> None:
    """Figure 5: planted keys a search recovered, before and after it was rebuilt for the construction."""

    def found(log: str, label: str) -> tuple[int, int]:
        m = re.search(rf"^{re.escape(label)}: (\d+) of (\d+) above", _log(f"keysearch/{log}"), re.M)
        if m is None:
            raise ValueError(f"{label} missing from {log}")
        return int(m[1]), int(m[2])

    def layer(log: str) -> tuple[int, int]:
        a, b = found(log=log, label="FIRFUMFERENFE"), found(log=log, label="DIVINITY")
        return a[0] + b[0], a[1] + b[1]

    rows = [
        (
            "key skips on doublets",
            found("r129_skip_power_2026-11-01.out", "skip"),
            found("r130_skip_search_2026-11-01.out", "skip"),
        ),
        ("keyword layer on a book", layer("r150_blind_2026-11-02.out"), layer("r151_layered_2026-11-02.out")),
        (
            "sign set by word index",
            found("r156_signs_2026-11-02.out", "sign by index"),
            found("r160_signaware_2026-11-02.out", "sign by index"),
        ),
        (
            "sign set by word sum",
            found("r156_signs_2026-11-02.out", "sign by sum"),
            found("r160_signaware_2026-11-02.out", "sign by sum"),
        ),
    ]
    print(f"📊 fig5: {[(n, a, b) for n, a, b in rows]}")
    fig, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    for yi, (_, (a, n), (b, m)) in zip(y, rows, strict=True):
        ax.plot([100 * a / n, 100 * b / m], [yi, yi], color=GREY, lw=1, zorder=1)
        ax.scatter([100 * a / n], [yi], color=GREY, zorder=2)
        ax.scatter([100 * b / m], [yi], color=BLUE, zorder=2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 105)
    ax.set_xlabel("planted keys recovered (%)")
    (_, (a0, n0), (b0, m0)) = rows[0]
    figstyle.label_at(ax, x=100 * a0 / n0, y=y[0] + 0.3, text="first search", colour=GREY, ha="center")
    figstyle.label_at(ax, x=100 * b0 / m0, y=y[0] + 0.3, text="rebuilt search", colour=BLUE, ha="center")
    _save(fig=fig, name="fig5_power.png")


def widths() -> None:
    """Figure 3: held-out line breaks a balanced breaker reproduces, by the space added to each rune's width (AU1)."""
    m = re.search(r"fitting-half share by bearing: (.*)$", _log("statistics/au1_widths_2026-10-31.out"), re.M)
    if m is None:
        raise ValueError("AU1 line missing")
    pts = [(int(b), float(s)) for b, s in re.findall(r"(\d+) px ([\d.]+)", m[1])]
    print(f"📊 fig3: {pts}")
    fig, ax = plt.subplots(figsize=(4.5, 3), constrained_layout=True)
    ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], color=BLUE, marker="o")
    ax.set_xlabel("space added to each rune's ink width (px)")
    ax.set_ylabel("line breaks reproduced (%)")
    ax.set_ylim(0, 100)
    _save(fig=fig, name="fig3_linebreaks.png")


def square() -> None:
    """Figure 7: page 48's 11 x 11 square of rune prime values, with its top row and left column sums."""
    page = t3.pages()[48][1]
    vals = t3.VALUES[np.array(t3.runes(page))].reshape(11, 11)
    print(f"📊 fig7: top row {vals[0].sum()}, left column {vals[:, 0].sum()}")
    fig, ax = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    ax.imshow(vals, cmap="Greys", vmin=0, vmax=t3.VALUES.max() * 1.6)
    for (i, j), v in np.ndenumerate(vals):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=6.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"top row sums to {vals[0].sum()}, left column to {vals[:, 0].sum()}:\nthe pixel size of 3301's 2016 hint image",
        fontsize=9,
    )
    _save(fig=fig, name="fig7_page48.png")


def families() -> None:
    """Figure 6: tests per family on the dossier, coloured by whether the family is closed."""
    s = DOSSIER.read_text(encoding="utf-8")
    a = s.index('<nav class="famnav">')
    t = s[a : s.index("<h2", a)]
    cards = [
        (m[1].strip(), m[2], len(re.findall(r"<tr", m[3])) - 1)
        for m in re.finditer(r'<h3>(.*?)<span class="verdict ([^"]+)">.*?</span>(.*?)(?=<h3>|\Z)', t, re.S)
    ]
    print(f"📊 fig6: {sum(c[2] for c in cards)} tests in {len(cards)} families")
    colour = {"v-out": GREY, "v-open": RED, "v-note": BLUE}
    fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
    y = np.arange(len(cards))[::-1]
    ax.barh(y, [c[2] for c in cards], color=[colour[c[1]] for c in cards])
    for yi, c in zip(y, cards, strict=True):
        ax.text(c[2] + 1.5, float(yi), str(c[2]), va="center", fontsize=8, color=GREY)
    ax.set_yticks(y, [c[0].replace("&#39;", "'").replace("&amp;", "&") for c in cards])
    ax.set_xlabel("tests")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colour.values()]
    ax.legend(
        handles,
        ["closed: nothing found", "open: described, not explained", "limits of the searches"],
        frameon=False,
        loc="upper right",
    )
    ax.set_xlim(0, 135)
    _save(fig=fig, name="fig6_families.png")


def main() -> None:
    """Draw every research figure."""
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (doublets, prime_units, widths, closeness, power, square):
        draw()


if __name__ == "__main__":
    main()
