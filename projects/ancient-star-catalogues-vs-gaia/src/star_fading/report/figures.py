"""Draw the note's figure into out/fig/: each Ptolemy star's residual from the Hipparcos fit of catalogue_outliers
against its V magnitude, with θ and ζ Eridani marked and the frozen top-2% line drawn."""

import os

import matplotlib.pyplot as plt
import numpy as np
from probe_common import figstyle

from star_fading.ranking.catalogue_outliers import CATALOGUES, QUALIFIER, THETA_ERI, TOP_SHARE, table

OUT = "out/fig"
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
ZETA_ERI = "15197"


def ptolemy() -> None:
    """Draw Ptolemy's residuals against V magnitude into out/fig/."""
    colour = {r["HIP"]: float(r["B-V"]) for r in table("hip_bv") if r["B-V"]}
    name, mag, qual = CATALOGUES["ptolemy"]
    rows = []
    for r in table(name):
        if r["I"] not in ("1", "2") or r["HIP"] not in colour or r[mag] not in "123456" or not r["Vmag"]:
            continue
        rows.append((r["HIP"], int(r[mag]) + QUALIFIER.get(r[str(qual)], 0.0), float(r["Vmag"]), colour[r["HIP"]]))
    hip = [x[0] for x in rows]
    v = np.array([x[2] for x in rows])
    design = np.column_stack([np.ones(len(rows)), v, [x[3] for x in rows]])
    y = np.array([x[1] for x in rows])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    z = (y - design @ coef) / (y - design @ coef).std()
    cut = np.sort(z)[int(np.ceil(TOP_SHARE * len(rows))) - 1]
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    ax.plot(v, z, "o", color=BLUE, ms=2.5, alpha=0.5, mec="none")
    ax.axhline(cut, color=INK2, lw=0.8, ls="--")
    ax.annotate("brightest-residual 2%", (v.min(), cut), xytext=(0, -4), textcoords="offset points", ha="left",
                va="bottom", fontsize=7, color=INK, bbox={"fc": "white", "ec": "none", "pad": 0.5})  # fmt: skip
    for h, label in ((THETA_ERI, "θ Eridani"), (ZETA_ERI, "ζ Eridani")):
        k = hip.index(h)
        ax.plot(v[k], z[k], "o", color=ORANGE, ms=5)
        ax.annotate(label, (v[k], z[k]), xytext=(5, -2), textcoords="offset points", fontsize=7, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Hipparcos V magnitude")
    ax.set_ylabel("Residual from the fit\n(SD, brighter up)")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_ptolemy.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    figstyle.apply()
    ptolemy()
