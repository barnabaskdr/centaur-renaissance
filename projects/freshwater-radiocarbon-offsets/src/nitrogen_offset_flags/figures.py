"""Draw the note's figure into out/fig/: where the 847 dated individuals lie, by whether a 10 km herbivore baseline
screens them and whether the frozen line flags them, and the screened individuals' excess against that line.
The table is built as flag_list.py builds it, copied since that script's sha256 is pinned in probe.md.
Arguments: HAND_DIR. Run with lab.py run and the plots group."""

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from probe_common import figstyle

from nitrogen_offset_flags.linked_individuals import SAME_BP, SAME_KM, cima, isoarch
from nitrogen_offset_flags.near_baseline_flags import FLAG_PERMIL, excess, herbivores, organic

OUT, LAND = "out/fig", "dl/ne_50m_land.geojson"  # Natural Earth 1:50m land, v5.1.2
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


def _table(hand: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = pd.read_excel(
        hand / "isoarch" / "isoarch-export-2026-11-14.xlsx",
        sheet_name=["Materials", "Samples", "Organic measures", "Radiocarbon measures"],
    )
    herb, n15 = herbivores(hand=hand, x=x), organic(x=x)
    b = cima(hand=hand)
    b = pd.DataFrame({"lat": b["lat"], "lon": b["lon"], "bp": b["bp"], "n15": b["n15"]})
    i = isoarch(hand=hand)
    i = pd.DataFrame(
        {"lat": i["Latitude"], "lon": i["Longitude"], "bp": i["bp"], "n15": i["Material identifier"].map(n15)}
    ).dropna(subset=["lat", "lon", "bp", "n15"])
    dup = [
        bool(
            (
                (np.hypot(b["lat"] - la, (b["lon"] - lo) * np.cos(np.radians(la))) * 111 < SAME_KM)
                & ((b["bp"] - bp).abs() <= SAME_BP)
            ).any()
        )
        for la, lo, bp in zip(i["lat"], i["lon"], i["bp"], strict=True)
    ]
    t = pd.concat([b, i[~np.array(dup, bool)]], ignore_index=True)
    t["excess"] = excess(h=t, herb=herb)
    return t, herb


def _land(ax: Axes) -> None:
    for f in json.loads(Path(LAND).read_text())["features"]:
        g = f["geometry"]
        for poly in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            ring = np.array(poly[0])
            ax.fill(ring[:, 0], ring[:, 1], color="#f4f4f4", ec="#c8c8c8", lw=0.3, zorder=0)


def screen(hand: Path) -> None:
    """Draw the map of screened and flagged individuals beside their excess against the flag line."""
    t, herb = _table(hand=hand)
    none, base = t[t["excess"].isna()], t[t["excess"].notna()]
    flag = base[base["excess"] >= FLAG_PERMIL]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), width_ratios=(1.25, 1), constrained_layout=True)
    ax = axs[0]
    _land(ax=ax)
    ax.plot(herb["lon"], herb["lat"], ".", color="#777777", ms=1, alpha=0.5, label=f"herbivore values ({len(herb):,})")
    ax.plot(none["lon"], none["lat"], "o", mfc="none", mec=INK2, ms=3, mew=0.6, label=f"no baseline ({len(none)})")
    ax.plot(base["lon"], base["lat"], "o", color=BLUE, ms=3, label=f"screened ({len(base)})")
    ax.plot(flag["lon"], flag["lat"], "D", color=ORANGE, mec=INK, mew=0.5, ms=5, label=f"flagged ({len(flag)})")
    ax.set_xlim(-25, 35)
    ax.set_ylim(34, 68)
    ax.set_aspect(1 / np.cos(np.radians(50)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, handletextpad=0.2)
    ax.set_title("a  Dated individuals after 500 CE", loc="left", fontsize=8, color=INK)
    ax = axs[1]
    ax.hist(base["excess"], bins=np.arange(-8, 5.5, 0.5), color=BLUE, alpha=0.85)
    ax.axvline(FLAG_PERMIL, color=ORANGE, lw=1.2, ls="--")
    ax.set_xlabel("δ¹⁵N minus (local herbivore median + 6‰) (‰)")
    ax.set_ylabel("Individuals")
    ax.set_title("b  Excess of the screened individuals", loc="left", fontsize=8, color=INK)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_screen.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    screen(hand=Path(sys.argv[1]))
