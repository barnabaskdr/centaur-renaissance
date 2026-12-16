"""Show the displaced trigger's floor on impact parameter: CMS's 2016H menus ask each of its two muons for more than
0.01 cm from the beam spot. Prints its firing rate in SingleMuon 2016H tag-and-probe pairs, both muons above 25 GeV, by
the smaller |dxy| and |dxy|/sigma of the pair. The skim's |dxy| is to the primary vertex, so the edge blurs."""

from itertools import pairwise

import numpy as np
import pyarrow.parquet as pq

SKIM = "dl/data/skim_tagprobe_2016H"
TRIGGER = "HLT_DoubleMu23NoFiltersNoVtxDisplaced"
PT_MIN = 25.0  # GeV, above both 23 GeV legs
FLOOR = 0.01  # cm
DXY_EDGES = (0.0, 0.002, 0.004, 0.006, 0.008, 0.01, 0.012, 0.015, 0.02, 0.05, 0.1, 1.0)  # cm
SIG_EDGES = (5.0, 10.0, 20.0, 200.0)


def main() -> None:
    """Print the firing rate by smaller |dxy|, then by smaller significance with the share under the floor."""
    names = [TRIGGER, *(f"mu{i}_{k}" for i in (0, 1) for k in ("pt", "dxy", "dxyErr"))]
    table = pq.read_table(SKIM, columns=names)
    t = {k: table[k].to_numpy() for k in names}
    keep = np.minimum(t["mu0_pt"], t["mu1_pt"]) > PT_MIN
    fired = t[TRIGGER][keep]
    dxy = np.minimum(abs(t["mu0_dxy"]), abs(t["mu1_dxy"]))[keep]
    sig = np.minimum(abs(t["mu0_dxy"]) / t["mu0_dxyErr"], abs(t["mu1_dxy"]) / t["mu1_dxyErr"])[keep]
    print(
        f"{keep.sum()} pairs, both muons above {PT_MIN} GeV; median |dxy| error {np.median(t['mu0_dxyErr'][keep]):.4f} cm"
    )
    for lo, hi in pairwise(DXY_EDGES):
        s = (dxy >= lo) & (dxy < hi)
        print(f"smaller |dxy| {lo}-{hi} cm: {s.sum()} pairs, fired {fired[s].mean():.4f}")
    for lo, hi in pairwise(SIG_EDGES):
        s = (sig >= lo) & (sig < hi)
        print(f"smaller |dxy|/sigma {lo:.0f}-{hi:.0f}: {s.sum()} pairs, fired {fired[s].mean():.4f}, "
              f"{np.mean(dxy[s] < FLOOR):.3f} with |dxy| under {FLOOR} cm")  # fmt: skip


if __name__ == "__main__":
    main()
