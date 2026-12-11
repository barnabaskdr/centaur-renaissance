"""Draw the note's figures into out/fig/: per window of both scans (scan.py's logs), observed over expected at the best
cut and the best local significance against the global 3σ line; and the selected mass spectra (check-2026-11-30/
spectrum.csv, from referee_checks.py yields). From the probe folder:
uv run python -m muon_pair_anomaly.report.figures"""

import csv
import os
import re
from statistics import NormalDist

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from probe_common import figstyle

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
WINDOW = re.compile(
    r"^window\s+\d+ SR ([\d.]+)-([\d.]+) GeV: .*?: (\d+) vs ([\d.]+) \+- ([\d.]+), local Z ([\d.]+), "
    r"global Z [\d.]+( \(Upsilon window\))?"
)
TRIALS, LINE = 140, 3.0  # frozen: Bonferroni over 20 windows and 7 cuts, global line in σ


def scan() -> None:
    """Draw the local significance of every window and cut against the frozen line."""
    gauss = NormalDist()
    local_line = gauss.inv_cdf(1 - (1 - gauss.cdf(LINE)) / TRIALS)
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.4), sharex=True, constrained_layout=True, height_ratios=(1.2, 1))
    sets = (("out/scan2_os.log", BLUE, "Opposite-sign pairs (target)", -0.2),
            ("out/scan2_ss.log", ORANGE, "Same-sign pairs (control)", 0.2))  # fmt: skip
    with open(sets[0][0]) as fh:
        labels = [f"{float(m[1]):.1f}–{float(m[2]):.1f}" for ln in fh if (m := WINDOW.match(ln))]
    for path, colour, name, dx in sets:
        with open(path) as fh:
            rows = [m.groups() for ln in fh if (m := WINDOW.match(ln))]
        x = [i + dx for i in range(len(rows))]
        obs = [int(r[2]) / float(r[3]) for r in rows]
        err = [float(r[4]) / float(r[3]) for r in rows]
        axs[0].bar(x, [2 * e for e in err], bottom=[1 - e for e in err], width=0.36, color=colour, alpha=0.2, lw=0)
        deficit = [float(r[5]) == 0 for r in rows]
        axs[0].plot(x, obs, "o", color=colour, ms=4, lw=0, label=name)
        axs[0].plot([xi for xi, d in zip(x, deficit, strict=True) if d], [o for o, d in zip(obs, deficit, strict=True) if d],
                    "o", color=colour, ms=4, mfc="white")  # fmt: skip
        axs[1].bar(x, [float(r[5]) for r in rows], width=0.36, color=colour, lw=0)
        zero = [xi for xi, r in zip(x, rows, strict=True) if float(r[5]) == 0]
        axs[1].plot(zero, [0.06] * len(zero), "v", color=colour, ms=5.5, mfc="none", clip_on=False)
        if colour == BLUE:
            for i, r in enumerate(rows):
                if r[6]:
                    for ax in axs:
                        ax.axvspan(i - 0.5, i + 0.5, color=INK2, alpha=0.08, lw=0)
    axs[0].axhline(1, color=INK2, lw=0.8)
    axs[0].set_ylim(0.4, 2.0)
    axs[0].set_ylabel("Observed / expected\n(band: expected ±1σ)")
    axs[0].legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    axs[0].text(0.5, axs[0].get_ylim()[1], "Υ", fontsize=8, color=INK2, ha="center", va="top")
    axs[1].axhline(local_line, color=INK2, lw=0.8, ls="--")
    axs[1].annotate(f"needed for global {LINE:.0f}σ over {TRIALS} trials", (len(labels) - 0.5, local_line),
                    xytext=(0, -10), textcoords="offset points", ha="right", fontsize=7.5, color=INK)  # fmt: skip
    axs[1].set_ylim(0, local_line + 0.4)
    axs[1].set_ylabel("Best local\nsignificance (σ)")
    axs[1].set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right", fontsize=7.5)
    axs[1].set_xlabel("Signal region, dimuon mass (GeV)")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_scan.{ext}")
    plt.close(fig)


def spectrum() -> None:
    """Draw the opposite-sign and same-sign dimuon spectra."""
    with open("out/check-2026-11-30/spectrum.csv") as fh:
        rows = list(csv.DictReader(fh))
    lo, hi = [float(r["lo"]) for r in rows], [float(r["hi"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.0, 3.0), constrained_layout=True)
    for key, colour, name in (("os", BLUE, "Opposite-sign pairs"), ("ss", ORANGE, "Same-sign pairs")):
        dens = [int(r[key]) / (b - a) for r, a, b in zip(rows, lo, hi, strict=True)]
        ax.stairs(dens, [*lo, hi[-1]], color=colour, lw=1.2, label=name)
    ax.axvspan(9.0, 50.2, color=INK2, alpha=0.06, lw=0)
    ax.text(9.3, 30, "signal regions", fontsize=7.5, color=INK)
    for m, text in ((19.6, "Δφ cut acts above\n(17+8 GeV legs)"), (38.7, "Δφ cut acts above\n(23+23 GeV legs)")):
        ax.axvline(m, color=INK2, lw=0.8, ls=":")
        ax.text(m * 1.03, ax.get_ylim()[1] * 0.97, text, va="top", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 30, 50, 80], labels=["5", "10", "20", "30", "50", "80"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Dimuon mass (GeV, log scale)")
    ax.set_ylabel("Events per GeV")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig2_spectrum.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    scan()
    spectrum()
